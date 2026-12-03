"""Typed population coordinates (not renderer-specific chart options)."""

from typing import Literal

from pydantic import FiniteFloat

from .config import Contract, NonNegativeCount, Probability


class Curves(Contract):
    roc: tuple[tuple[float, float], ...] = ()
    pr: tuple[tuple[float, float], ...] = ()
    reason: str | None = None


class SweepPoint(Contract):
    threshold: Probability
    TP: NonNegativeCount
    FP: NonNegativeCount
    FN: NonNegativeCount
    TN: NonNegativeCount
    precision: FiniteFloat | None = None
    recall: FiniteFloat | None = None
    f1: FiniteFloat | None = None
    mean_value: FiniteFloat | None = None


class CalibrationBin(Contract):
    left: FiniteFloat
    right: FiniteFloat
    count: NonNegativeCount
    mean_score: FiniteFloat | None = None
    observed_rate: FiniteFloat | None = None


class Murphy(Contract):
    reliability: FiniteFloat
    resolution: FiniteFloat
    uncertainty: FiniteFloat
    brier: FiniteFloat


class Histogram(Contract):
    edges: tuple[float, ...]
    positive: tuple[int, ...]
    negative: tuple[int, ...]


class Calibration(Contract):
    strategy: Literal["uniform", "quantile"]
    bins: tuple[CalibrationBin, ...] = ()
    ece: FiniteFloat | None = None
    mce: FiniteFloat | None = None
    exact: Murphy | None = None
    binned: Murphy | None = None
    histogram: Histogram | None = None
    reason: str | None = None


class TrendPeriod(Contract):
    start: str
    count: NonNegativeCount
    prevalence: FiniteFloat | None = None
    mean_score: FiniteFloat | None = None
    roc_auc: FiniteFloat | None = None
    average_precision: FiniteFloat | None = None
    f1: FiniteFloat | None = None
    mae: FiniteFloat | None = None
    rmse: FiniteFloat | None = None
    bias: FiniteFloat | None = None
    accuracy: FiniteFloat | None = None
    macro_f1: FiniteFloat | None = None
    weight_sum: FiniteFloat | None = None


class Trends(Contract):
    period: str
    periods: tuple[TrendPeriod, ...] = ()
    invalid_times: NonNegativeCount = 0
    reason: str | None = None


class ParitySummary(Contract):
    points: tuple[tuple[float, float], ...] = ()
    bins: tuple[tuple[int, ...], ...] = ()
    x_edges: tuple[float, ...] = ()
    y_edges: tuple[float, ...] = ()
    min_val: FiniteFloat | None = None
    max_val: FiniteFloat | None = None


class ResidualQQ(Contract):
    theoretical: tuple[float, ...] = ()
    observed: tuple[float, ...] = ()
