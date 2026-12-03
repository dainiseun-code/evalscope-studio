"""Exact score boundaries and reusable row-ordinal decision policies."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import lcm

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..chartdata import SweepPoint
from ..config import Contract, Costs
from ..models import ModelKind, OperatingPoint

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
DEFAULT_COSTS = Costs()


@dataclass(frozen=True, slots=True)
class PreparedScores:
    order: Ints
    sorted_ordinals: Ints
    starts: Ints  # first sorted offset per distinct score
    thresholds: Floats  # descending distinct values
    alerts: Ints  # counts below include all-negative sentinel at index 0
    tp: Ints
    fp: Ints
    w_alerts: Floats | None = None
    w_tp: Floats | None = None
    w_fp: Floats | None = None


def prepare_scores(
    y: ArrayLike,
    scores: ArrayLike,
    ordinals: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> PreparedScores:
    truth = np.asarray(y, dtype=np.bool_)
    prob = np.asarray(scores, dtype=np.float64)
    ordinal = (
        np.arange(truth.size, dtype=np.int64)
        if ordinals is None
        else np.asarray(ordinals, dtype=np.int64)
    )
    if (
        not truth.size
        or truth.ndim != 1
        or truth.shape != prob.shape
        or ordinal.shape != prob.shape
    ):
        raise ValueError("expected nonempty aligned truth, score and ordinal vectors")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != truth.shape or np.any(w < 0) or float(np.sum(w)) <= 0):
        raise ValueError("weights must align with truth and have positive total")
    order = np.lexsort((ordinal, -prob)).astype(np.int64, copy=False)
    sorted_prob = prob[order]
    starts = np.r_[0, np.flatnonzero(sorted_prob[:-1] != sorted_prob[1:]) + 1]
    alerts = np.r_[starts, truth.size]
    tp = np.r_[0, np.cumsum(truth[order], dtype=np.int64)[alerts[1:] - 1]]
    w_alerts: Floats | None = None
    w_tp: Floats | None = None
    w_fp: Floats | None = None
    if w is not None:
        w_ord = w[order]
        w_alerts = np.r_[0.0, np.cumsum(w_ord, dtype=np.float64)[alerts[1:] - 1]]
        w_tp = np.r_[0.0, np.cumsum(w_ord * truth[order], dtype=np.float64)[alerts[1:] - 1]]
        w_fp = w_alerts - w_tp
        for arr in (w_alerts, w_tp, w_fp):
            arr.flags.writeable = False
    arrays = PreparedScores(
        order,
        ordinal[order],
        starts,
        sorted_prob[starts],
        alerts,
        tp,
        alerts - tp,
        w_alerts=w_alerts,
        w_tp=w_tp,
        w_fp=w_fp,
    )
    for a in (
        arrays.order,
        arrays.sorted_ordinals,
        starts,
        arrays.thresholds,
        alerts,
        tp,
        arrays.fp,
    ):
        a.flags.writeable = False
    return arrays


class SolveResult(Contract):
    point: OperatingPoint | None
    achieved: float | None
    alert_count: int | None
    reason: str | None = None


def default_point(model: str, kind: ModelKind, threshold: float, costs: Costs) -> OperatingPoint:
    if kind == "hard":
        return OperatingPoint(
            model=model, method="hard_label", decision_rule="identity", costs=costs
        )
    return OperatingPoint(
        model=model, method="threshold", decision_rule=">=", threshold=threshold, costs=costs
    )


def decision_mask(
    scores: ArrayLike, ordinals: ArrayLike | None, point: OperatingPoint
) -> NDArray[np.bool_]:
    values = np.asarray(scores)
    if point.method == "hard_label":
        return values.astype(np.bool_)
    if point.method == "all_negative" or (point.method == "capacity" and point.capacity_rows == 0):
        return np.zeros(values.size, dtype=np.bool_)
    if point.method == "capacity":
        assert point.cutoff is not None and point.tie_ordinal is not None
        ordinal = np.arange(values.size) if ordinals is None else np.asarray(ordinals)
        return np.asarray(
            (values > point.cutoff) | ((values == point.cutoff) & (ordinal <= point.tie_ordinal)),
            dtype=np.bool_,
        )
    assert point.threshold is not None
    return np.asarray(values >= point.threshold, dtype=np.bool_)


def _exact_cost_optimum(p: PreparedScores, costs: Costs, maximize: bool) -> tuple[int, float]:
    """Drop the fixed baseline, rank exact decimal totals, then restore the baseline."""
    tp, fp, fn, tn = (Fraction(str(v)) for v in (costs.tp, costs.fp, costs.fn, costs.tn))
    dt, df = tp - fn, fp - tn
    scale = lcm(dt.denominator, df.denominator)
    t, f = int(dt * scale), int(df * scale)
    pos, neg = int(p.tp[-1]), int(p.fp[-1])
    limit = int(np.iinfo(np.int64).max)
    if max(abs(t), abs(f), abs(t) * pos + abs(f) * neg) <= limit:
        totals = t * p.tp + f * p.fp
        i = int(np.argmax(totals) if maximize else np.argmin(totals))
    else:
        # Python integer comparisons remain exact even across hundreds of decimal places.
        select = max if maximize else min
        i = select(range(p.tp.size), key=lambda j: t * int(p.tp[j]) + f * int(p.fp[j]))
    achieved = (fn * pos + tn * neg + dt * int(p.tp[i]) + df * int(p.fp[i])) / (pos + neg)
    return i, float(achieved)


def solve(
    model: str,
    prepared: PreparedScores,
    method: str,
    *,
    costs: Costs = DEFAULT_COSTS,
    floor: float = 0.8,
    capacity_percent: float = 2.0,
) -> SolveResult:
    p = prepared
    tp, fp, a = p.tp, p.fp, p.alerts
    n = int(a[-1])
    if not 0 <= floor <= 1 or not 0 <= capacity_percent <= 100:
        raise ValueError("floor must be in [0,1] and capacity_percent in [0,100]")
    if method == "top_k":
        k = int(n * Decimal(str(capacity_percent)) / 100)
        i = int(np.searchsorted(a, k, side="left"))
        point = OperatingPoint(
            model=model,
            method="capacity",
            decision_rule="top_k",
            capacity_rows=k,
            capacity_percent=capacity_percent,
            cutoff=float(p.thresholds[i - 1]) if k else None,
            tie_ordinal=int(p.sorted_ordinals[k - 1]) if k else None,
            tie_rule="base_order",
            costs=costs,
            solver=method,
            provenance="user_selected",
        )
        return SolveResult(point=point, achieved=k / n, alert_count=k)
    if method in {"min_cost", "max_payoff"}:
        if p.w_tp is not None and p.w_fp is not None:
            w_tp, w_fp = p.w_tp, p.w_fp
            w_pos, w_neg = float(w_tp[-1]), float(w_fp[-1])
            w_fn, w_tn = w_pos - w_tp, w_neg - w_fp
            totals = (w_tp * costs.tp + w_fp * costs.fp + w_fn * costs.fn + w_tn * costs.tn) / (
                w_pos + w_neg
            )
            i = int(np.argmax(totals) if method == "max_payoff" else np.argmin(totals))
            achieved = float(totals[i])
        else:
            i, achieved = _exact_cost_optimum(p, costs, method == "max_payoff")
    else:
        wtp = p.w_tp if p.w_tp is not None else tp.astype(np.float64)
        wfp = p.w_fp if p.w_fp is not None else fp.astype(np.float64)
        wa = p.w_alerts if p.w_alerts is not None else a.astype(np.float64)
        wpos = float(wtp[-1])
        wn = float(wa[-1])
        with np.errstate(invalid="ignore", divide="ignore"):
            if method == "max_f1":
                obj = 2 * wtp / (wa + wpos)
            elif method == "youden":
                # A common denominator keeps mathematically tied objectives tied.
                obj = (wtp * (wn - wpos) - wfp * wpos) / (wpos * (wn - wpos))
            elif method == "precision_floor":
                obj = np.where(wtp / wa >= floor, wtp / wpos, np.nan)
            elif method == "recall_floor":
                obj = np.where(wtp / wpos >= floor, wtp / wa, np.nan)
            else:
                raise ValueError(f"unknown solver: {method}")
        if not np.any(np.isfinite(obj)):
            return SolveResult(
                point=None, achieved=None, alert_count=None, reason="no_feasible_point"
            )
        i = int(np.nanargmax(obj))
        achieved = float(obj[i])
    point = OperatingPoint(
        model=model,
        method="threshold" if i else "all_negative",
        decision_rule=">=" if i else "never",
        threshold=float(p.thresholds[i - 1]) if i else None,
        costs=costs,
        solver=method,
        objective="payoff" if method == "max_payoff" else "cost",
        provenance="full_data_solved",
    )
    return SolveResult(point=point, achieved=achieved, alert_count=int(a[i]))


def sweep(prepared: PreparedScores, *, costs: Costs = DEFAULT_COSTS) -> tuple[SweepPoint, ...]:
    grid = np.arange(101) / 100
    idx = np.searchsorted(-prepared.thresholds, -grid, side="right")
    pos, neg = int(prepared.tp[-1]), int(prepared.fp[-1])
    ct, cf, cn, cz = (Fraction(str(v)) for v in (costs.tp, costs.fp, costs.fn, costs.tn))
    points = []
    for t, i in zip(grid, idx, strict=True):
        tp, fp = int(prepared.tp[i]), int(prepared.fp[i])
        fn, tn = pos - tp, neg - fp
        if prepared.w_tp is not None and prepared.w_fp is not None:
            wtp, wfp = float(prepared.w_tp[i]), float(prepared.w_fp[i])
            wpos, wneg = float(prepared.w_tp[-1]), float(prepared.w_fp[-1])
            wfn, wtn = wpos - wtp, wneg - wfp
            walerts = wtp + wfp
            prec = wtp / walerts if walerts > 0 else None
            rec = wtp / wpos if wpos > 0 else None
            f1_val = 2 * wtp / (walerts + wpos) if (walerts + wpos) > 0 else None
            mv = float(
                (wtp * costs.tp + wfp * costs.fp + wfn * costs.fn + wtn * costs.tn) / (wpos + wneg)
            )
        else:
            alerts = tp + fp
            prec = tp / alerts if alerts else None
            rec = tp / pos if pos else None
            f1_val = 2 * tp / (alerts + pos) if alerts + pos else None
            mv = float((tp * ct + fp * cf + fn * cn + tn * cz) / (pos + neg))
        points.append(
            SweepPoint(
                threshold=float(t),
                TP=tp,
                FP=fp,
                FN=fn,
                TN=tn,
                precision=prec,
                recall=rec,
                f1=f1_val,
                mean_value=mv,
            )
        )
    return tuple(points)
