"""Strict request and response contracts for the loopback Live API."""

from __future__ import annotations

import json
from typing import Annotated, Literal, Self

from pydantic import AliasChoices, BeforeValidator, Field, model_validator

from ..chartdata import Calibration, Trends
from ..config import Contract, Costs, EvalConfig, OpenProbability, Probability, SliceLens, TaskKind
from ..metrics.thresholds import SolveResult
from ..models import (
    DatasetMetadata,
    EvaluationReport,
    Label,
    MulticlassCalibration,
    OperatingPoint,
    PairedComparison,
    RowFilter,
    SliceResult,
    SliceRun,
)

Name = Annotated[str, Field(min_length=1)]
PositiveCount = Annotated[int, Field(gt=0)]
RoundCount = Annotated[int, Field(gt=0, le=10_000)]
PairNames = Annotated[list[Name], Field(min_length=2, max_length=2)]
ModelMapping = Name | Annotated[list[Name], Field(min_length=2)]
FileSpec = Name | Annotated[list[ModelMapping], Field(min_length=2, max_length=2)]
ActiveView = Literal["overview", "comparison", "calibration", "slices", "explorer"]
SnapshotFormat = Literal["html", "json", "markdown", "md"]
RowsFormat = Literal["csv", "parquet"]
Solver = Literal[
    "max_f1", "youden", "min_cost", "max_payoff", "precision_floor", "recall_floor", "top_k"
]


def _json_config(value: object) -> object:
    # FastAPI decodes JSON before Pydantic validation. Validate embedded settings in
    # JSON mode so JSON arrays can represent typed tuples, without loosening scalars.
    if isinstance(value, dict):
        return EvalConfig.model_validate_json(json.dumps(value))
    return value


class InspectRequest(Contract):
    path: Name


class LoadRequest(Contract):
    path: Name | None = None
    upload_handle: Name | None = None
    base: Name | None = None
    model_files: dict[Name, FileSpec] | None = None
    preset: Name | None = None
    y_true: Name | None = None
    models: dict[Name, ModelMapping] | None = None
    id_col: Name | None = None
    group_col: Name | None = None
    time_col: Name | None = None
    weight_col: Name | None = None
    task: TaskKind = "binary"
    exclude_cols: list[Name] = Field(default_factory=list)
    pos_label: Label | None = None
    class_labels: list[Label] | None = None
    splitlint_report: Name | None = None
    config: Annotated[EvalConfig, BeforeValidator(_json_config)] | None = None

    @model_validator(mode="after")
    def _source_mode(self) -> Self:
        if sum(v is not None for v in (self.path, self.upload_handle, self.base, self.preset)) != 1:
            raise ValueError("Provide exactly one source: path, upload_handle, base, or preset.")
        if self.preset is not None:
            if (
                any(
                    val is not None
                    for val in (
                        self.y_true,
                        self.models,
                        self.model_files,
                        self.id_col,
                        self.group_col,
                        self.time_col,
                        self.weight_col,
                        self.pos_label,
                        self.class_labels,
                        self.config,
                    )
                )
                or self.task != "binary"
                or self.exclude_cols
            ):
                raise ValueError("A preset already supplies its dataset mappings.")
        elif self.y_true is None:
            raise ValueError("A truth column (y_true) is required.")
        elif self.base is not None:
            if not self.model_files or self.models is not None or self.id_col is None:
                raise ValueError("Joined input requires base, model_files, and id_col, not models.")
        elif not self.models or self.model_files is not None:
            raise ValueError("A single table requires models, not model_files.")
        return self


class ContextRequest(Contract):
    dataset_version: Name
    points: dict[Name, OperatingPoint] = Field(
        default_factory=dict, validation_alias=AliasChoices("points", "operating_points")
    )
    costs: Costs | None = None
    model: Name | None = Field(default=None, validation_alias=AliasChoices("model", "active_model"))
    a: Name | None = None
    b: Name | None = None
    pair: PairNames | None = None
    lens: SliceLens | None = None
    target_class: Label | None = None
    retuned: bool = False
    threshold: Probability | None = None
    min_slice_support: PositiveCount | None = None
    min_verification_groups: PositiveCount | None = None
    max_slice_depth: Literal[2, 3] | None = None
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] | None = None
    bootstrap_rounds: RoundCount | None = None
    inference_rounds: RoundCount | None = None
    interval_level: OpenProbability | None = None
    fdr: OpenProbability | None = None
    calibration_bins: Annotated[int, Field(gt=0, le=200)] | None = Field(
        default=None, validation_alias=AliasChoices("calibration_bins", "bins", "bin_count")
    )

    @model_validator(mode="after")
    def _pair_and_points(self) -> Self:
        if self.pair is not None and (self.a is not None or self.b is not None):
            raise ValueError("Provide either pair or both a and b.")
        if (self.a is None) != (self.b is None):
            raise ValueError("An ordered pair requires both a and b.")
        pair = self.ordered_pair
        if pair is not None and pair[0] == pair[1]:
            raise ValueError("An ordered pair requires two distinct model names.")
        return self

    @property
    def ordered_pair(self) -> tuple[str, str] | None:
        if self.pair is not None:
            return self.pair[0], self.pair[1]
        if self.a is not None and self.b is not None:
            return self.a, self.b
        return None


class OverviewRequest(ContextRequest):
    inference: bool = True
    include_slices: bool = True


class ThresholdRequest(ContextRequest):
    method: Solver = Field(validation_alias=AliasChoices("method", "solver"))
    objective: Literal["cost", "payoff"] | None = None
    floor: Probability = 0.8
    capacity_percent: Annotated[float, Field(ge=0, le=100)] = Field(
        default=2.0,
        validation_alias=AliasChoices("capacity_percent", "top_k_percent", "k_percent"),
    )


class CalibrationRequest(ContextRequest):
    strategy: Literal["uniform", "quantile"] = Field(
        default="uniform", validation_alias=AliasChoices("strategy", "binning", "bin_strategy")
    )
    period: Literal["auto", "day", "week", "month"] = Field(
        default="auto", validation_alias=AliasChoices("period", "granularity")
    )


class RowSelection(ContextRequest):
    filters: Annotated[list[RowFilter], Field(max_length=64)] = Field(default_factory=list)
    sort_by: Name | None = None
    descending: bool = False


class RowsRequest(RowSelection):
    page: PositiveCount = 1
    page_size: Annotated[int, Field(gt=0, le=1000)] = 20


class RowsExportRequest(RowsRequest):
    format: RowsFormat = "csv"


class SnapshotRequest(RowSelection):
    strategy: Literal["uniform", "quantile"] = "uniform"
    period: Literal["auto", "day", "week", "month"] = "auto"
    format: SnapshotFormat = "html"
    max_sample_rows: Annotated[int, Field(ge=0, le=10_000)] | None = Field(
        default=None, validation_alias=AliasChoices("max_sample_rows", "sample_cap")
    )
    no_samples: bool | None = None
    active_view: ActiveView = "overview"


class Capabilities(Contract):
    probability_models: tuple[str, ...] = ()
    model_comparison: bool = False
    slices: bool = False
    trends: bool = False
    row_export: bool = False
    snapshot_export: bool = False


class StateResponse(Contract):
    dataset_version: str | None
    metadata: DatasetMetadata | None
    config: EvalConfig | None
    provenance_note: str
    status: Literal["setup", "loaded"]
    capabilities: Capabilities


class OverviewResponse(EvaluationReport):
    dataset_version: str


class ThresholdResponse(SolveResult):
    dataset_version: str


class CalibrationResponse(Contract):
    dataset_version: str
    calibration: Calibration
    multiclass_calibration: MulticlassCalibration | None = None
    trends: Trends
    biases: tuple[SliceResult, ...] = ()


class CompareResponse(Contract):
    dataset_version: str
    comparison: PairedComparison
    regression: SliceRun


class SlicesResponse(Contract):
    dataset_version: str
    run: SliceRun
