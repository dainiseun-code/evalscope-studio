"""Public v1 evaluation and snapshot contracts."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, FiniteFloat, JsonValue, PrivateAttr, model_validator
from typing_extensions import TypedDict

from .chartdata import Calibration, Curves, ParitySummary, ResidualQQ, SweepPoint, Trends
from .config import Contract, Costs, EvalConfig, NonNegativeCount, Probability, SliceLens, TaskKind

if TYPE_CHECKING:
    from .evaluation import AnalysisContext

Label = str | int | float | bool
ModelKind = Literal["prob", "hard", "continuous", "multiclass_prob", "multiclass_hard"]
SchemaVersion = Literal["1.0", "1.1", "2.0"]
PathInput = str | PathLike[str]


class ColumnMetadata(Contract):
    name: str
    dtype: str
    roles: tuple[
        Literal["truth", "prediction", "id", "group", "time", "weight", "excluded", "feature"],
        ...,
    ]


class LabelMapping(Contract):
    positive: Label
    negative: Label | None


class ModelMetadata(Contract):
    name: str
    column: str
    kind: ModelKind
    columns: tuple[str, ...] = ()


class UpstreamSummary(Contract):
    schema_version: str | None = None
    tool_version: str | None = None
    status: Literal["pass", "warn", "fail", "unavailable"]
    counts: dict[str, NonNegativeCount] = Field(default_factory=dict)
    reason: str | None = None


class DatasetMetadata(Contract):
    display_name: str
    row_count: NonNegativeCount
    feature_count: NonNegativeCount
    columns: tuple[ColumnMetadata, ...]
    y_true: str
    task: TaskKind = "binary"
    pos_label: Label | None = None
    label_mapping: LabelMapping | None = None
    class_labels: tuple[Label, ...] = ()
    model_names: tuple[str, ...]
    models: tuple[ModelMetadata, ...]
    id_col: str | None = None
    group_col: str | None = None
    time_col: str | None = None
    weight_col: str | None = None
    effective_features: tuple[str, ...] = ()
    invalid_times: NonNegativeCount = 0
    provenance_note: str = "Use held-out or out-of-fold predictions for evaluation."
    upstream: UpstreamSummary | None = None
    warnings: tuple[str, ...] = ()


class Interval(Contract):
    lower: FiniteFloat
    upper: FiniteFloat
    level: Annotated[float, Field(gt=0, lt=1)]
    method: str
    valid_draws: NonNegativeCount | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("interval lower bound cannot exceed its upper bound")
        return self


class MetricEstimate(Contract):
    metric_id: str
    value: FiniteFloat | None
    unit: Literal["count", "fraction", "cost_per_row", "unitless"]
    direction: Literal["higher", "lower", "neither"]
    support: NonNegativeCount
    denominator: NonNegativeCount | None = None
    weighted_support: FiniteFloat | None = None
    weighted_denominator: FiniteFloat | None = None
    interval: Interval | None = None
    reason: str | None = None
    uncertainty_reason: str | None = None
    requested_draws: NonNegativeCount | None = None
    valid_draws: NonNegativeCount | None = None
    seed: NonNegativeCount | None = None
    p_value: Probability | None = None

    @model_validator(mode="after")
    def _explain_unavailable(self) -> Self:
        if self.value is None and (not self.reason or self.interval is not None):
            raise ValueError("an unavailable metric must have a reason and no interval")
        return self


class OperatingPoint(Contract):
    model: str
    method: Literal[
        "threshold",
        "hard_label",
        "capacity",
        "all_negative",
        "continuous",
        "multiclass_argmax",
        "multiclass_hard",
    ]
    threshold: Probability | None = None
    decision_rule: Literal[">=", "identity", "top_k", "never"]
    costs: Costs = Field(default_factory=Costs)
    capacity_rows: NonNegativeCount | None = None
    tie_rule: Literal["base_order"] | None = None
    cutoff: Probability | None = None
    tie_ordinal: NonNegativeCount | None = None
    capacity_percent: Annotated[float, Field(ge=0, le=100)] | None = None
    solver: str | None = None
    objective: Literal["cost", "payoff"] = "cost"
    provenance: Literal["fixed", "user_selected", "full_data_solved", "discovery_solved"] = "fixed"

    @model_validator(mode="after")
    def _coherent_policy(self) -> Self:
        if self.method == "threshold":
            valid = self.threshold is not None and self.decision_rule == ">="
        elif self.method in ("hard_label", "continuous", "multiclass_argmax", "multiclass_hard"):
            valid = self.threshold is None and self.decision_rule == "identity"
        elif self.method == "all_negative":
            valid = self.threshold is None and self.decision_rule == "never"
        else:
            valid = (
                self.threshold is None
                and self.decision_rule == "top_k"
                and self.capacity_rows is not None
                and self.tie_rule is not None
                and (
                    (self.capacity_rows == 0 and self.cutoff is None and self.tie_ordinal is None)
                    or (
                        self.capacity_rows > 0
                        and self.cutoff is not None
                        and self.tie_ordinal is not None
                    )
                )
            )
        if self.method != "capacity" and any(
            field is not None
            for field in (
                self.capacity_rows,
                self.tie_rule,
                self.cutoff,
                self.tie_ordinal,
                self.capacity_percent,
            )
        ):
            valid = False
        if not valid:
            raise ValueError("operating point fields must match the decision method")
        return self


class ConfusionCounts(TypedDict):
    TP: NonNegativeCount
    FP: NonNegativeCount
    FN: NonNegativeCount
    TN: NonNegativeCount


class QuadrantCounts(TypedDict):
    both_right: NonNegativeCount
    both_wrong: NonNegativeCount
    only_a_right: NonNegativeCount
    only_b_right: NonNegativeCount


class McNemar(Contract):
    method: str
    p_value: Probability
    discordant: NonNegativeCount
    note: str | None = None


class ScoreBins(Contract):
    edges: tuple[float, ...]
    counts: tuple[tuple[int, ...], ...]


class DeltaHistogram(Contract):
    edges: tuple[float, ...]
    counts: tuple[int, ...]


class PairedComparison(Contract):
    model_a: str
    model_b: str
    quadrants: QuadrantCounts | None = None
    deltas: dict[str, MetricEstimate] = Field(default_factory=dict)
    mcnemar: McNemar | None = None
    scatter: tuple[tuple[float, float, int], ...] = ()
    score_bins: ScoreBins | None = None
    delta_histogram: DeltaHistogram | None = None
    score_reason: str | None = None
    reason: str | None = None


class PredicateCondition(Contract):
    column: str
    operator: Literal[
        "lt",
        "le",
        "eq",
        "ne",
        "ge",
        "gt",
        "is_null",
        "is_not_null",
        "is_in",
        "not_in",
        "ne_missing",
        "is_null_or_in",
        "f32_le",
        "f32_gt",
    ]
    value: Label | None = None
    values: Annotated[tuple[Label, ...], Field(strict=False)] = ()
    numeric: bool = False
    impute: FiniteFloat | None = None

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        membership = self.operator in ("is_in", "not_in", "is_null_or_in")
        if (membership or self.operator in ("is_null", "is_not_null")) != (self.value is None):
            raise ValueError("only membership and null predicates omit the scalar value")
        if self.values and not membership:
            raise ValueError("only membership predicates take a list of values")
        if (self.operator in ("f32_le", "f32_gt")) != (self.impute is not None):
            raise ValueError("tree numeric predicates must freeze their imputation value")
        if self.impute is not None and not isinstance(self.value, (float, int)):
            raise ValueError("tree thresholds must be numeric")
        return self


class PredicateAnd(Contract):
    operator: Literal["and"] = "and"
    children: Annotated[tuple[PredicateNode, ...], Field(min_length=2, strict=False)]


class PredicateOr(Contract):
    operator: Literal["or"] = "or"
    children: Annotated[tuple[PredicateNode, ...], Field(min_length=2, strict=False)]


PredicateNode = Annotated[
    PredicateCondition | PredicateAnd | PredicateOr, Field(discriminator="operator")
]


class ConfusionFilter(Contract):
    kind: Literal["confusion"] = "confusion"
    model: str
    cell: Literal["TP", "FP", "FN", "TN"]


class DisagreementFilter(Contract):
    kind: Literal["disagreement"] = "disagreement"
    a: str
    b: str
    quadrant: Literal["both_right", "only_b_right", "only_a_right", "both_wrong"]


class DecisionFilter(Contract):
    kind: Literal["decision"] = "decision"
    model: str
    positive: bool = True


class FeatureFilter(Contract):
    kind: Literal["feature"] = "feature"
    predicate: PredicateNode


class SliceFilter(Contract):
    kind: Literal["slice"] = "slice"
    predicate: PredicateNode
    population: Literal["verification", "discovery", "all"] = "verification"
    lens: SliceLens = "overall_error"
    seed: NonNegativeCount | None = None
    target_class: Label | None = None


class SearchFilter(Contract):
    kind: Literal["search"] = "search"
    text: Annotated[str, Field(min_length=1, max_length=2048)]
    columns: Annotated[tuple[str, ...], Field(strict=False)] = ()


class MulticlassConfusionFilter(Contract):
    kind: Literal["multiclass_confusion"] = "multiclass_confusion"
    model: str
    true_class: Label
    predicted_class: Label


RowFilter = Annotated[
    ConfusionFilter
    | MulticlassConfusionFilter
    | DisagreementFilter
    | FeatureFilter
    | SliceFilter
    | SearchFilter
    | DecisionFilter,
    Field(discriminator="kind"),
]


class RedactedFilter(Contract):
    kind: Literal["redacted"] = "redacted"
    label: Literal["Filter redacted"] = "Filter redacted"


class SliceResult(Contract):
    model: str
    lens: SliceLens
    partition_seed: NonNegativeCount
    partition_id: str
    predicate: PredicateNode | None
    predicate_redacted: bool = False
    discovery_support: NonNegativeCount
    verification_support: NonNegativeCount
    weighted_discovery_support: FiniteFloat | None = None
    weighted_support: FiniteFloat | None = None
    weighted_complement_support: FiniteFloat | None = None
    baseline: MetricEstimate | None = None
    slice_estimate: MetricEstimate | None = None
    lift: MetricEstimate | None = None
    p_value: Probability | None = None
    q_value: Probability | None = None
    family_size: NonNegativeCount
    status: Literal["verified", "exploratory", "unavailable"]
    reasons: tuple[str, ...] = ()
    label: str = ""
    sources: tuple[str, ...] = ()
    discovery_mean: FiniteFloat | None = None
    discovery_lift: FiniteFloat | None = None
    verification_fraction: Probability | None = None
    complement_support: NonNegativeCount = 0
    effective_slice_groups: FiniteFloat | None = None
    effective_complement_groups: FiniteFloat | None = None
    valid_draws: NonNegativeCount = 0
    method: str | None = None
    calibration_bias: FiniteFloat | None = None


class SliceRun(Contract):
    model: str
    lens: SliceLens
    pair: tuple[str, str] | None = None
    target_class: Label | None = None
    partition_id: str
    seed: NonNegativeCount
    discovery_rows: NonNegativeCount = 0
    verification_rows: NonNegativeCount = 0
    discovery_groups: NonNegativeCount | None = None
    verification_groups: NonNegativeCount | None = None
    discovery_prevalence: Probability | None = None
    verification_prevalence: Probability | None = None
    discovery_eligible: NonNegativeCount = 0
    verification_eligible: NonNegativeCount = 0
    family_size: NonNegativeCount = 0
    results: tuple[SliceResult, ...] = ()
    notes: tuple[str, ...] = ()
    reason: str | None = None
    operating_points: dict[str, OperatingPoint] = Field(default_factory=dict)
    settings: EvalConfig


class SamplePrivacy(Contract):
    population_total: NonNegativeCount
    sample_cap: NonNegativeCount
    redacted: bool


class SnapshotState(Contract):
    active_model: str | None = None
    pair: tuple[str, str] | None = None
    operating_points: dict[str, OperatingPoint] = Field(default_factory=dict)
    lens: SliceLens = "overall_error"
    filter: PredicateNode | None = None  # v1 vertical-slice compatibility
    filters: tuple[RowFilter | RedactedFilter, ...] = ()
    active_view: Literal["overview", "comparison", "calibration", "slices", "explorer"] = "overview"
    matched: NonNegativeCount | None = None
    sort_by: str | None = None
    descending: bool = False
    retuned: bool = False
    calibration_strategy: Literal["uniform", "quantile"] = "uniform"
    calibration_bins: NonNegativeCount = 10
    period: Literal["auto", "day", "week", "month"] = "auto"
    target_class: Label | None = None


class CapturedCohort(Contract):
    filters: tuple[RowFilter | RedactedFilter, ...]
    total: NonNegativeCount
    sample_indices: tuple[NonNegativeCount, ...] = ()
    distributions: tuple[dict[str, JsonValue], ...] = ()
    polars_code: str | None = None
    pandas_code: str | None = None


class MulticlassConfusion(Contract):
    labels: tuple[Label, ...]
    counts: tuple[tuple[NonNegativeCount, ...], ...]


class PerClassMetrics(Contract):
    label: Label
    support: NonNegativeCount
    weighted_support: FiniteFloat | None = None
    metrics: dict[str, MetricEstimate]


class MulticlassCalibration(Contract):
    confidence: Calibration | None = None
    ovr: dict[str, Calibration] = Field(default_factory=dict)


class EvaluationReport(Contract):
    schema_version: SchemaVersion = "1.0"
    metadata: DatasetMetadata
    config: EvalConfig = Field(default_factory=EvalConfig)
    operating_points: dict[str, OperatingPoint]
    leaderboard: dict[str, dict[str, MetricEstimate]]
    confusions: dict[str, ConfusionCounts]
    multiclass_confusions: dict[str, MulticlassConfusion] = Field(default_factory=dict)
    per_class: dict[str, tuple[PerClassMetrics, ...]] = Field(default_factory=dict)
    multiclass_calibration: dict[str, MulticlassCalibration] = Field(default_factory=dict)
    curves: dict[str, Curves] = Field(default_factory=dict)
    sweeps: dict[str, tuple[SweepPoint, ...]] = Field(default_factory=dict)
    calibration: dict[str, dict[str, Calibration]] = Field(default_factory=dict)
    trends: dict[str, Trends] = Field(default_factory=dict)
    parity: dict[str, ParitySummary] = Field(default_factory=dict)
    residual_qq: dict[str, ResidualQQ] = Field(default_factory=dict)
    comparisons: tuple[PairedComparison, ...] = ()
    comparison_reason: str | None = None
    slices: tuple[SliceResult, ...] = ()
    slice_runs: tuple[SliceRun, ...] = ()
    sample_rows: tuple[dict[str, JsonValue], ...] = ()
    privacy: SamplePrivacy
    captured_state: SnapshotState | None = None
    cohorts: tuple[CapturedCohort, ...] = ()

    # Correctness bits provide on-demand ordered comparisons but are never public.
    _correctness: dict[str, bytes] = PrivateAttr(default_factory=dict)
    _context: AnalysisContext | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _enforce_privacy(self) -> Self:
        if (self.config.no_samples or self.privacy.redacted) and self.sample_rows:
            raise ValueError("redacted reports cannot contain sample rows")
        if self.config.effective_sample_cap == 0 or self.privacy.redacted:
            if any(pair.scatter for pair in self.comparisons) or any(
                item.points for item in self.parity.values()
            ):
                raise ValueError(
                    "redacted reports must use aggregate score bins, not scatter points"
                )
        if len(self.sample_rows) > min(self.privacy.sample_cap, self.config.effective_sample_cap):
            raise ValueError("sample rows exceed the configured cap")
        if any(
            i >= len(self.sample_rows) for cohort in self.cohorts for i in cohort.sample_indices
        ):
            raise ValueError("captured cohort references a missing sample")
        return self

    def __getstate__(self) -> dict[str, object]:
        state = super().__getstate__()
        state["__pydantic_private__"] = {"_correctness": {}, "_context": None}
        return state

    def compare(self, model_a: str, model_b: str) -> PairedComparison:
        """Return an ordered pair; offline reports only have captured comparisons."""
        from .evaluation import _compare

        return _compare(self, model_a, model_b)

    def to_markdown(self) -> str:
        from .export.markdown import render_markdown

        return render_markdown(self)

    def to_json(self, path: PathInput) -> None:
        from .export.snapshot import write_atomic

        write_atomic(Path(path), self.model_dump_json(indent=2) + "\n")

    def to_html(self, path: PathInput) -> None:
        from .export.snapshot import write_html

        write_html(self, Path(path))


class EvalSnapshot(Contract):
    schema_version: SchemaVersion = "1.0"
    report: EvaluationReport
    state: SnapshotState | None = None
    markdown: str = ""
    permitted_interactions: tuple[
        Literal[
            "select_model", "select_pair", "preview_grid", "inspect_samples", "export_summaries"
        ],
        ...,
    ] = ("select_model", "select_pair", "preview_grid", "inspect_samples", "export_summaries")
