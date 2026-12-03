"""Paired population summaries and presentation-safe direction reversals."""

from __future__ import annotations

from collections.abc import Mapping
from math import comb, erfc, sqrt
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from ..models import (
    DeltaHistogram,
    McNemar,
    MetricEstimate,
    PairedComparison,
    QuadrantCounts,
    ScoreBins,
)
from .classification import HARD_REASON

if TYPE_CHECKING:
    from ..evaluation import AnalysisContext

MetricDraws = Mapping[str, Mapping[str, NDArray[np.float64]]]

SCATTER_CAP = 256
_SCORE_BIN_COUNT = 10
_DELTA_BIN_COUNT = 21
_PAIRED_METRICS = ("roc_auc", "average_precision", "brier", "log_loss", "f1", "accuracy")
_REGRESSION_PAIRED_METRICS = ("mae", "rmse", "r2", "bias", "median_abs_error")
_MULTICLASS_PAIRED_METRICS = (
    "accuracy",
    "macro_f1",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "top_1_class_accuracy",
    "top_2_class_accuracy",
    "top_3_class_accuracy",
    "top_4_class_accuracy",
    "top_5_class_accuracy",
    "log_loss",
    "brier",
    "roc_auc",
    "average_precision",
)
SINGLE_MODEL_REASON = "Pairwise comparison requires a second model."
_MIXED_OBJECTIVES_REASON = "Expected cost and expected payoff are not comparable objectives."
_REGRESSION_QUADRANT_REASON = (
    "Binary confusion quadrants and McNemar are not applicable to regression."
)
_MULTICLASS_HARD_SCORE_REASON = "Hard predictions only — per-class probabilities required."


def mcnemar(b: int, c: int, *, clustered: bool = False) -> McNemar:
    """Row-level McNemar: exact below 25 discordances, corrected chi-square otherwise."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be nonnegative")
    discordant = b + c
    if discordant < 25:
        method = "exact"
        lower_tail = sum(comb(discordant, i) for i in range(min(b, c) + 1))
        probability = min(1.0, (2 * lower_tail) / (2**discordant))
    else:
        method = "continuity_corrected"
        # For χ² with 1 df, SF(x) = erfc(sqrt(x / 2)).
        probability = erfc(max(abs(b - c) - 1, 0) / sqrt(2.0 * discordant))
    return McNemar(
        method=method,
        p_value=probability,
        discordant=discordant,
        note=(
            "McNemar assumes independent rows; repeated clusters violate this assumption. "
            "Use paired cluster bootstrap intervals for cluster-aware uncertainty."
            if clustered
            else None
        ),
    )


def sample_indices(total: int, cap: int, seed: int) -> NDArray[np.intp]:
    """Reuse the same rows across pairs; omit IDs and cap points independently at 256."""
    count = min(total, cap, SCATTER_CAP)
    if count == total or not count:
        return np.arange(count, dtype=np.intp)
    selected = np.random.default_rng(seed).choice(total, size=count, replace=False)
    return np.asarray(np.sort(selected), dtype=np.intp)


def _delta_histogram(
    delta: NDArray[np.float64], *, lo_hi: tuple[float, float] | None = None
) -> DeltaHistogram:
    # A zero-centered bin and symmetric outward edge ties make reversing a histogram exact.
    mids = _DELTA_BIN_COUNT // 2
    scale = 1.0
    if lo_hi is not None:
        max_abs = float(max(abs(lo_hi[0]), abs(lo_hi[1])))
        scale = max_abs if max_abs > 0.0 else 1.0
    edges = (np.arange(-_DELTA_BIN_COUNT, _DELTA_BIN_COUNT + 1, 2) / _DELTA_BIN_COUNT) * scale
    offsets = np.searchsorted(edges[mids + 1 : -1], np.abs(delta), side="right")
    positions = np.where(delta < 0, mids - offsets, mids + offsets)
    counts = np.bincount(positions, minlength=_DELTA_BIN_COUNT)
    return DeltaHistogram(
        edges=tuple(float(v) for v in edges),
        counts=tuple(int(v) for v in counts),
    )


def _score_bins(
    a: NDArray[np.float64], b: NDArray[np.float64], *, bounds: tuple[float, float] = (0.0, 1.0)
) -> ScoreBins:
    lo, hi = bounds
    if lo >= hi:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, _SCORE_BIN_COUNT + 1)
    values, _, _ = np.histogram2d(a, b, bins=(edges, edges))
    return ScoreBins(
        edges=tuple(float(v) for v in edges),
        counts=tuple(tuple(int(count) for count in row) for row in values),
    )


def _point_delta(
    name: str,
    a: MetricEstimate,
    b: MetricEstimate,
    *,
    model_a: str,
    model_b: str,
) -> MetricEstimate:
    problems = [
        f"{model}: {metric.reason}"
        for model, metric in ((model_a, a), (model_b, b))
        if metric.value is None
    ]
    return MetricEstimate(
        metric_id=name,
        value=b.value - a.value if a.value is not None and b.value is not None else None,
        unit=a.unit,
        direction=a.direction,
        support=a.support,
        denominator=a.denominator if a.denominator == b.denominator else None,
        reason="; ".join(problems) if problems else None,
    )


def _comparative_deltas(
    context: AnalysisContext,
    leaderboard: Mapping[str, Mapping[str, MetricEstimate]],
    model_a: str,
    model_b: str,
    draws: MetricDraws | None,
    method: str,
) -> dict[str, MetricEstimate]:
    from .bootstrap import summarize

    if context.dataset.metadata.task == "regression":
        out: dict[str, MetricEstimate] = {}
        for name in _REGRESSION_PAIRED_METRICS:
            point = _point_delta(
                name,
                leaderboard[model_a][name],
                leaderboard[model_b][name],
                model_a=model_a,
                model_b=model_b,
            )
            if draws is not None:
                a_draws = draws[model_a].get(name)
                b_draws = draws[model_b].get(name)
                if a_draws is not None and b_draws is not None:
                    point = summarize(
                        point,
                        b_draws - a_draws,
                        level=context.config.interval_level,
                        rounds=context.config.bootstrap_rounds,
                        seed=context.config.seed,
                        method=method,
                        paired=True,
                    )
            out[name] = point
        return out

    if context.dataset.metadata.task == "multiclass":
        out_mc: dict[str, MetricEstimate] = {}
        for name in _MULTICLASS_PAIRED_METRICS:
            if name not in leaderboard[model_a] or name not in leaderboard[model_b]:
                continue
            point = _point_delta(
                name,
                leaderboard[model_a][name],
                leaderboard[model_b][name],
                model_a=model_a,
                model_b=model_b,
            )
            if draws is not None:
                a_draws = draws[model_a].get(name)
                b_draws = draws[model_b].get(name)
                if a_draws is not None and b_draws is not None:
                    point = summarize(
                        point,
                        b_draws - a_draws,
                        level=context.config.interval_level,
                        rounds=context.config.bootstrap_rounds,
                        seed=context.config.seed,
                        method=method,
                        paired=True,
                    )
            out_mc[name] = point
        return out_mc

    objective_a = context.points[model_a].objective
    objective_b = context.points[model_b].objective
    out = {}
    names: tuple[str, ...] = _PAIRED_METRICS
    if objective_a == objective_b:
        names += ("expected_cost" if objective_a == "cost" else "expected_payoff",)
    for name in names:
        point = _point_delta(
            name,
            leaderboard[model_a][name],
            leaderboard[model_b][name],
            model_a=model_a,
            model_b=model_b,
        )
        if draws is not None:
            a_draws = draws[model_a].get(name)
            b_draws = draws[model_b].get(name)
            if a_draws is not None and b_draws is not None:
                point = summarize(
                    point,
                    b_draws - a_draws,
                    level=context.config.interval_level,
                    rounds=context.config.bootstrap_rounds,
                    seed=context.config.seed,
                    method=method,
                    paired=True,
                )
        out[name] = point
    if objective_a != objective_b:
        direction: Literal["lower", "higher"]
        for name, direction in (("expected_cost", "lower"), ("expected_payoff", "higher")):
            out[name] = MetricEstimate(
                metric_id=name,
                value=None,
                unit="cost_per_row",
                direction=direction,
                support=len(context.dataset.y),
                reason=_MIXED_OBJECTIVES_REASON,
            )
    return out


def compare_pair(
    context: AnalysisContext,
    leaderboard: Mapping[str, Mapping[str, MetricEstimate]],
    correctness: Mapping[str, NDArray[np.bool_]],
    model_a: str,
    model_b: str,
    *,
    draws: MetricDraws | None,
    method: str,
    scatter_indices: NDArray[np.intp],
    clustered: bool,
) -> PairedComparison:
    """Build an ordered full-population comparison from shared bootstrap draws."""
    if context.dataset.metadata.task == "regression":
        a_scores, b_scores = context.dataset.scores[model_a], context.dataset.scores[model_b]
        diff = b_scores - a_scores
        reg_histogram: DeltaHistogram | None = _delta_histogram(
            diff, lo_hi=(float(np.min(diff)), float(np.max(diff)))
        )
        reg_scatter: tuple[tuple[float, float, int], ...] = ()
        reg_bins: ScoreBins | None = None
        if scatter_indices.size:
            reg_scatter = tuple(
                (float(a_scores[i]), float(b_scores[i]), 0) for i in scatter_indices
            )
        else:
            lo = float(min(np.min(a_scores), np.min(b_scores)))
            hi = float(max(np.max(a_scores), np.max(b_scores)))
            reg_bins = _score_bins(a_scores, b_scores, bounds=(lo, hi))
        return PairedComparison(
            model_a=model_a,
            model_b=model_b,
            quadrants=None,
            deltas=_comparative_deltas(context, leaderboard, model_a, model_b, draws, method),
            mcnemar=None,
            scatter=reg_scatter,
            score_bins=reg_bins,
            delta_histogram=reg_histogram,
            reason=_REGRESSION_QUADRANT_REASON,
        )

    a_correct, b_correct = correctness[model_a], correctness[model_b]
    both_right = int(np.count_nonzero(a_correct & b_correct))
    b = int(np.count_nonzero(a_correct)) - both_right
    c = int(np.count_nonzero(b_correct)) - both_right
    quadrants = QuadrantCounts(
        both_right=both_right,
        both_wrong=len(a_correct) - both_right - b - c,
        only_a_right=b,
        only_b_right=c,
    )
    scatter: tuple[tuple[float, float, int], ...] = ()
    bins: ScoreBins | None = None
    histogram: DeltaHistogram | None = None
    score_reason = None
    if context.dataset.metadata.task == "multiclass":
        probs_a = context.dataset.probs.get(model_a)
        probs_b = context.dataset.probs.get(model_b)
        y_int = context.dataset.y_int
        if probs_a is not None and probs_b is not None and y_int is not None:
            row_idx = np.arange(y_int.size)
            a_p = probs_a[row_idx, y_int]
            b_p = probs_b[row_idx, y_int]
            histogram = _delta_histogram(b_p - a_p)
            if scatter_indices.size:
                scatter = tuple(
                    (float(a_p[i]), float(b_p[i]), int(y_int[i])) for i in scatter_indices
                )
            else:
                bins = _score_bins(a_p, b_p)
        else:
            score_reason = _MULTICLASS_HARD_SCORE_REASON
    elif all(context.points[name].method != "hard_label" for name in (model_a, model_b)):
        a_scores, b_scores = context.dataset.scores[model_a], context.dataset.scores[model_b]
        histogram = _delta_histogram(b_scores - a_scores)
        if scatter_indices.size:
            y = context.dataset.y
            scatter = tuple(
                (float(a_scores[i]), float(b_scores[i]), int(y[i])) for i in scatter_indices
            )
        else:
            bins = _score_bins(a_scores, b_scores)
    else:
        score_reason = HARD_REASON
    return PairedComparison(
        model_a=model_a,
        model_b=model_b,
        quadrants=quadrants,
        deltas=_comparative_deltas(context, leaderboard, model_a, model_b, draws, method),
        mcnemar=mcnemar(b, c, clustered=clustered),
        scatter=scatter,
        score_bins=bins,
        delta_histogram=histogram,
        score_reason=score_reason,
    )


def reverse_comparison(comparison: PairedComparison) -> PairedComparison:
    """Reverse every ordered statistic without another bootstrap or row scan."""
    quadrants = comparison.quadrants
    if quadrants is not None:
        quadrants = QuadrantCounts(
            both_right=quadrants["both_right"],
            both_wrong=quadrants["both_wrong"],
            only_a_right=quadrants["only_b_right"],
            only_b_right=quadrants["only_a_right"],
        )
    deltas = {}
    for name, estimate in comparison.deltas.items():
        interval = estimate.interval
        if interval is not None:
            interval = interval.model_copy(
                update={"lower": -interval.upper, "upper": -interval.lower}
            )
        deltas[name] = estimate.model_copy(
            update={
                "value": -estimate.value if estimate.value is not None else None,
                "interval": interval,
            }
        )
    bins = comparison.score_bins
    if bins is not None:
        bins = bins.model_copy(update={"counts": tuple(zip(*bins.counts, strict=True))})
    histogram = comparison.delta_histogram
    if histogram is not None:
        histogram = histogram.model_copy(
            update={
                "edges": tuple(-value for value in reversed(histogram.edges)),
                "counts": histogram.counts[::-1],
            }
        )
    return comparison.model_copy(
        update={
            "model_a": comparison.model_b,
            "model_b": comparison.model_a,
            "quadrants": quadrants,
            "deltas": deltas,
            "scatter": tuple((b, a, y) for a, b, y in comparison.scatter),
            "score_bins": bins,
            "delta_histogram": histogram,
        }
    )
