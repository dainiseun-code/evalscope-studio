"""Validated settings shared by the Python API and serialized reports."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
OpenProbability = Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
PositiveCount = Annotated[int, Field(gt=0)]
NonNegativeCount = Annotated[int, Field(ge=0)]
TaskKind = Literal["binary", "regression", "multiclass"]
SliceLens = Literal[
    "overall_error",
    "fnr",
    "fpr",
    "brier",
    "log_loss",
    "model_b_regression",
    "abs_error",
    "sq_error",
    "signed_residual",
    "class_error",
]


class Contract(BaseModel):
    """Base for closed, strict v1 settings and public models."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class Costs(Contract):
    fp: FiniteFloat = 1.0
    fn: FiniteFloat = 1.0
    tp: FiniteFloat = 0.0
    tn: FiniteFloat = 0.0


class EvalConfig(Contract):
    task: TaskKind = "binary"
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 42
    bootstrap_rounds: PositiveCount = 500
    interval_level: OpenProbability = 0.95
    calibration_bins: PositiveCount = 10
    min_slice_support: PositiveCount = 50
    inference_rounds: PositiveCount = 1999
    scan_bins: Annotated[int, Field(ge=5, le=8)] = 6
    category_limit: PositiveCount = 12
    max_candidates: PositiveCount = 64
    min_verification_groups: PositiveCount = 30
    max_slice_depth: Literal[2, 3] = 3
    fdr: OpenProbability = 0.05
    max_sample_rows: NonNegativeCount = 200
    no_samples: bool = False
    threshold: Probability = 0.5
    costs: Costs = Field(default_factory=Costs)
    active_model: str | None = None
    default_pair: tuple[str, str] | None = None
    slice_lens: SliceLens = "overall_error"
    target_class: str | int | float | bool | None = None

    @property
    def effective_sample_cap(self) -> int:
        return 0 if self.no_samples else self.max_sample_rows

    @model_validator(mode="after")
    def _validate_model_selection(self) -> Self:
        if self.active_model is not None and not self.active_model.strip():
            raise ValueError("active_model must not be blank")
        if self.default_pair is not None:
            a, b = self.default_pair
            if not a.strip() or not b.strip() or a == b:
                raise ValueError("default_pair requires two distinct model names")
        return self
