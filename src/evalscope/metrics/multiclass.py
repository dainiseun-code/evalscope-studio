"""Point estimates, OvR/top-k/confusion summaries, calibration, and trends for multiclass."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from ..chartdata import Calibration, TrendPeriod, Trends
from ..models import (
    Label,
    MetricEstimate,
    ModelKind,
    MulticlassCalibration,
    MulticlassConfusion,
    PerClassMetrics,
)
from .calibration import calibration

LOG_EPSILON = 1e-15
HARD_REASON = "Hard predictions only — per-class probabilities required."
_INTERVAL = {"day": "1d", "week": "1w", "month": "1mo"}


@dataclass(frozen=True, slots=True)
class MulticlassBundle:
    confusion: MulticlassConfusion
    leaderboard: dict[str, MetricEstimate]
    per_class: tuple[PerClassMetrics, ...]
    calibration: MulticlassCalibration
    trends: Trends


def _metric(
    metric_id: str,
    value: float | None,
    *,
    support: int,
    denominator: int | None,
    weighted_support: float | None,
    weighted_denominator: float | None,
    direction: Literal["higher", "lower", "neither"] = "higher",
    unit: Literal["fraction", "unitless"] = "fraction",
    reason: str | None = None,
) -> MetricEstimate:
    return MetricEstimate(
        metric_id=metric_id,
        value=value,
        support=support,
        denominator=denominator,
        weighted_support=weighted_support,
        weighted_denominator=weighted_denominator,
        direction=direction,
        unit=unit,
        reason=reason,
    )


def _mean_defined(
    values: list[float | None], excluded: list[Label]
) -> tuple[float | None, str | None]:
    present = [val for val in values if val is not None]
    if not present:
        return None, "No class had a non-zero denominator."
    mean_val = float(sum(present) / len(present))
    if excluded:
        joined = ", ".join(repr(lbl) for lbl in excluded)
        return mean_val, f"Excluded classes with zero denominator: {joined}."
    return mean_val, None


def multiclass_core_metrics(
    y_int: ArrayLike,
    pred_int: ArrayLike,
    probs: ArrayLike | None,
    *,
    num_classes: int,
    kind: ModelKind,
    weights: ArrayLike | None = None,
) -> dict[str, float | None]:
    """Compute scalar multiclass metrics for bootstrap draws and summaries."""
    truth = np.asarray(y_int, dtype=np.int64)
    pred = np.asarray(pred_int, dtype=np.int64)
    n = truth.size
    if not n or pred.shape != truth.shape:
        raise ValueError("expected nonempty aligned multiclass truth and predictions")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    w_total = float(n) if w is None else float(np.sum(w))
    if w_total <= 0.0:
        raise ValueError("total observation weight must be positive")

    correct = pred == truth
    accuracy = (
        float(np.count_nonzero(correct) / n) if w is None else float(np.sum(w[correct]) / w_total)
    )

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for k in range(num_classes):
        y_k = truth == k
        p_k = pred == k
        tp_mask = y_k & p_k
        if w is None:
            tp = float(np.count_nonzero(tp_mask))
            pred_k = float(np.count_nonzero(p_k))
            true_k = float(np.count_nonzero(y_k))
        else:
            tp = float(np.sum(w[tp_mask]))
            pred_k = float(np.sum(w[p_k]))
            true_k = float(np.sum(w[y_k]))
        if pred_k > 0.0:
            precisions.append(tp / pred_k)
        if true_k > 0.0:
            recalls.append(tp / true_k)
        f1_den = pred_k + true_k
        if f1_den > 0.0:
            f1s.append((2.0 * tp) / f1_den)

    out: dict[str, float | None] = {
        "accuracy": accuracy,
        "macro_precision": float(sum(precisions) / len(precisions)) if precisions else None,
        "macro_recall": float(sum(recalls) / len(recalls)) if recalls else None,
        "macro_f1": float(sum(f1s) / len(f1s)) if f1s else None,
        "micro_precision": accuracy,
        "micro_recall": accuracy,
        "micro_f1": accuracy,
        "top_1_class_accuracy": accuracy,
    }
    max_k = min(5, num_classes)
    if kind == "multiclass_prob" and probs is not None:
        prob_arr = np.asarray(probs, dtype=np.float64)
        # Stable sort on negated probs breaks exact ties by lowest declared class index.
        ranked = np.argsort(-prob_arr, axis=1, kind="stable")
        for k in range(2, max_k + 1):
            hits = np.any(ranked[:, :k] == truth[:, None], axis=1)
            val = (
                float(np.count_nonzero(hits) / n) if w is None else float(np.sum(w[hits]) / w_total)
            )
            out[f"top_{k}_class_accuracy"] = val
        p_true = np.clip(prob_arr[np.arange(n), truth], LOG_EPSILON, 1.0 - LOG_EPSILON)
        log_l = -np.log(p_true)
        brier_rows = np.sum(prob_arr**2, axis=1) + 1.0 - 2.0 * prob_arr[np.arange(n), truth]
        if w is None:
            out["log_loss"] = float(np.mean(log_l))
            out["brier"] = float(np.mean(brier_rows))
        else:
            out["log_loss"] = float(np.sum(w * log_l) / w_total)
            out["brier"] = float(np.sum(w * brier_rows) / w_total)

        aucs: list[float] = []
        aps: list[float] = []
        for k in range(num_classes):
            y_bin = truth == k
            if w is None:
                pos_w = float(np.count_nonzero(y_bin))
                neg_w = float(n) - pos_w
            else:
                pos_w = float(np.sum(w[y_bin]))
                neg_w = w_total - pos_w
            if pos_w > 0.0 and neg_w > 0.0:
                aucs.append(float(roc_auc_score(y_bin, prob_arr[:, k], sample_weight=w)))
                aps.append(float(average_precision_score(y_bin, prob_arr[:, k], sample_weight=w)))
        out["roc_auc"] = float(sum(aucs) / len(aucs)) if aucs else None
        out["average_precision"] = float(sum(aps) / len(aps)) if aps else None
    else:
        for k in range(2, max_k + 1):
            out[f"top_{k}_class_accuracy"] = None
        out["log_loss"] = None
        out["brier"] = None
        out["roc_auc"] = None
        out["average_precision"] = None
    return out


def multiclass_trends(
    y_int: NDArray[np.int64],
    pred_int: NDArray[np.int64],
    probs: NDArray[np.float64] | None,
    times: pl.Series | None,
    *,
    num_classes: int,
    kind: ModelKind,
    period: str = "auto",
    weights: NDArray[np.float64] | None = None,
) -> Trends:
    if period != "auto" and period not in _INTERVAL:
        raise ValueError("period must be auto, day, week or month")
    if times is None:
        return Trends(period=period, invalid_times=0, reason="No time column mapped.")
    invalid = times.null_count()
    if invalid == len(times):
        return Trends(period=period, invalid_times=invalid, reason="No valid timestamps.")

    utc = times.cast(pl.Datetime(time_zone="UTC"))
    lo, hi = utc.min(), utc.max()
    assert isinstance(lo, datetime) and isinstance(hi, datetime)
    if period == "auto":
        span = hi - lo
        period = (
            "day"
            if span <= timedelta(days=60)
            else "week"
            if span <= timedelta(days=365)
            else "month"
        )
    bucket = utc.dt.truncate(_INTERVAL[period]).rename("start")
    grouped = (
        bucket.to_frame().with_row_index("row").drop_nulls().group_by("start").agg(pl.col("row"))
    )
    periods: list[TrendPeriod] = []
    for instant, idx in grouped.sort("start").iter_rows():
        w_slice = None if weights is None else weights[idx]
        p_slice = None if probs is None else probs[idx]
        core = multiclass_core_metrics(
            y_int[idx],
            pred_int[idx],
            p_slice,
            num_classes=num_classes,
            kind=kind,
            weights=w_slice,
        )
        mean_conf = (
            float(np.mean(np.max(p_slice, axis=1)))
            if p_slice is not None and w_slice is None
            else float(np.sum(w_slice * np.max(p_slice, axis=1)) / np.sum(w_slice))
            if p_slice is not None and w_slice is not None and float(np.sum(w_slice)) > 0.0
            else None
        )
        periods.append(
            TrendPeriod(
                start=instant.isoformat(),
                count=len(idx),
                accuracy=core["accuracy"],
                macro_f1=core["macro_f1"],
                mean_score=mean_conf,
                roc_auc=core["roc_auc"],
                average_precision=core["average_precision"],
                weight_sum=float(np.sum(w_slice)) if w_slice is not None else None,
            )
        )
    return Trends(period=period, periods=tuple(periods), invalid_times=invalid)


def multiclass_evaluate(
    y_int: ArrayLike,
    pred_int: ArrayLike,
    probs: ArrayLike | None,
    class_labels: tuple[Label, ...],
    *,
    kind: ModelKind,
    weights: ArrayLike | None = None,
    calibration_strategy: str = "uniform",
    calibration_bins: int = 10,
    times: pl.Series | None = None,
    period: str = "auto",
) -> MulticlassBundle:
    """Compute full multiclass metrics, KxK matrix, OvR class breakdown, and calibration."""
    truth = np.asarray(y_int, dtype=np.int64)
    pred = np.asarray(pred_int, dtype=np.int64)
    n = truth.size
    num_classes = len(class_labels)
    if num_classes < 2 or not n or pred.shape != truth.shape:
        raise ValueError("multiclass evaluation requires >= 2 classes and nonempty aligned arrays")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    w_n = float(np.sum(w)) if w is not None else None

    prob_arr = None if probs is None else np.asarray(probs, dtype=np.float64)
    if kind == "multiclass_prob" and (prob_arr is None or prob_arr.shape != (n, num_classes)):
        raise ValueError("multiclass_prob requires aligned (N, K) probability matrix")

    flat = truth * num_classes + pred
    counts_arr = np.bincount(flat, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    confusion = MulticlassConfusion(
        labels=class_labels,
        counts=tuple(tuple(int(c) for c in row) for row in counts_arr),
    )

    per_class_rows: list[PerClassMetrics] = []
    prec_vals: list[float | None] = []
    prec_excl: list[Label] = []
    rec_vals: list[float | None] = []
    rec_excl: list[Label] = []
    f1_vals: list[float | None] = []
    f1_excl: list[Label] = []
    auc_vals: list[float | None] = []
    auc_excl: list[Label] = []
    ap_vals: list[float | None] = []
    ap_excl: list[Label] = []
    ovr_cal: dict[str, Calibration] = {}

    for k, label in enumerate(class_labels):
        y_k = truth == k
        p_k = pred == k
        tp_mask = y_k & p_k
        sup_k = int(np.count_nonzero(y_k))
        pred_cnt_k = int(np.count_nonzero(p_k))
        if w is None:
            w_sup_k: float | None = None
            w_tp = float(np.count_nonzero(tp_mask))
            w_pred_k = float(pred_cnt_k)
            w_true_k = float(sup_k)
            w_neg_k = float(n - sup_k)
            w_pred_den: float | None = None
            w_true_den: float | None = None
            w_f1_den: float | None = None
            w_auc_den: float | None = None
        else:
            w_sup_k = float(np.sum(w[y_k]))
            w_tp = float(np.sum(w[tp_mask]))
            w_pred_k = float(np.sum(w[p_k]))
            w_true_k = w_sup_k
            w_neg_k = float(np.sum(w[~y_k]))
            w_pred_den = w_pred_k
            w_true_den = w_true_k
            w_f1_den = w_pred_k + w_true_k
            w_auc_den = w_true_k * w_neg_k

        cmetrics: dict[str, MetricEstimate] = {}
        prec = w_tp / w_pred_k if w_pred_k > 0.0 else None
        prec_vals.append(prec)
        if prec is None:
            prec_excl.append(label)
        cmetrics["precision"] = _metric(
            "precision",
            prec,
            support=sup_k,
            denominator=pred_cnt_k,
            weighted_support=w_sup_k,
            weighted_denominator=w_pred_den,
            reason=None if prec is not None else "Zero predicted count for class.",
        )

        rec = w_tp / w_true_k if w_true_k > 0.0 else None
        rec_vals.append(rec)
        if rec is None:
            rec_excl.append(label)
        cmetrics["recall"] = _metric(
            "recall",
            rec,
            support=sup_k,
            denominator=sup_k,
            weighted_support=w_sup_k,
            weighted_denominator=w_true_den,
            reason=None if rec is not None else "Zero true support for class.",
        )

        f1_num = 2.0 * w_tp
        f1_raw_den = pred_cnt_k + sup_k
        w_f1_raw_den = w_pred_k + w_true_k
        f1_v = f1_num / w_f1_raw_den if w_f1_raw_den > 0.0 else None
        f1_vals.append(f1_v)
        if f1_v is None:
            f1_excl.append(label)
        cmetrics["f1"] = _metric(
            "f1",
            f1_v,
            support=sup_k,
            denominator=f1_raw_den,
            weighted_support=w_sup_k,
            weighted_denominator=w_f1_den,
            reason=None if f1_v is not None else "Zero true and predicted support for class.",
        )

        if kind == "multiclass_prob" and prob_arr is not None:
            col_scores = prob_arr[:, k]
            if w_true_k > 0.0 and w_neg_k > 0.0:
                auc_v = float(roc_auc_score(y_k, col_scores, sample_weight=w))
                ap_v = float(average_precision_score(y_k, col_scores, sample_weight=w))
                auc_reason = None
            else:
                auc_v = None
                ap_v = None
                auc_reason = "OvR discrimination requires both positive and negative class rows."
                auc_excl.append(label)
                ap_excl.append(label)
            auc_vals.append(auc_v)
            ap_vals.append(ap_v)
            cmetrics["roc_auc"] = _metric(
                "roc_auc",
                auc_v,
                support=sup_k,
                denominator=sup_k * (n - sup_k) if auc_v is not None else None,
                weighted_support=w_sup_k,
                weighted_denominator=w_auc_den if auc_v is not None else None,
                reason=auc_reason,
            )
            cmetrics["average_precision"] = _metric(
                "average_precision",
                ap_v,
                support=sup_k,
                denominator=sup_k if ap_v is not None else None,
                weighted_support=w_sup_k,
                weighted_denominator=w_true_den if ap_v is not None else None,
                reason=auc_reason,
            )
            ovr_cal[str(label)] = calibration(
                y_k,
                col_scores,
                kind="prob",
                strategy=calibration_strategy,
                bins=calibration_bins,
                weights=w,
            )
        else:
            auc_vals.append(None)
            ap_vals.append(None)
            cmetrics["roc_auc"] = _metric(
                "roc_auc",
                None,
                support=sup_k,
                denominator=None,
                weighted_support=w_sup_k,
                weighted_denominator=None,
                reason=HARD_REASON,
            )
            cmetrics["average_precision"] = _metric(
                "average_precision",
                None,
                support=sup_k,
                denominator=None,
                weighted_support=w_sup_k,
                weighted_denominator=None,
                reason=HARD_REASON,
            )

        per_class_rows.append(
            PerClassMetrics(
                label=label,
                support=sup_k,
                weighted_support=w_sup_k,
                metrics=cmetrics,
            )
        )

    core = multiclass_core_metrics(
        truth, pred, prob_arr, num_classes=num_classes, kind=kind, weights=w
    )
    leaderboard: dict[str, MetricEstimate] = {}
    leaderboard["accuracy"] = _metric(
        "accuracy",
        core["accuracy"],
        support=n,
        denominator=n,
        weighted_support=w_n,
        weighted_denominator=w_n,
    )
    for mid, vals, excl in (
        ("macro_precision", prec_vals, prec_excl),
        ("macro_recall", rec_vals, rec_excl),
        ("macro_f1", f1_vals, f1_excl),
    ):
        val, reason = _mean_defined(vals, excl)
        leaderboard[mid] = _metric(
            mid,
            val,
            support=n,
            denominator=n,
            weighted_support=w_n,
            weighted_denominator=w_n,
            reason=reason,
        )
    for mid in ("micro_precision", "micro_recall", "micro_f1", "top_1_class_accuracy"):
        leaderboard[mid] = _metric(
            mid, core[mid], support=n, denominator=n, weighted_support=w_n, weighted_denominator=w_n
        )
    max_k = min(5, num_classes)
    for k in range(2, max_k + 1):
        mid = f"top_{k}_class_accuracy"
        leaderboard[mid] = _metric(
            mid,
            core[mid],
            support=n,
            denominator=n if kind == "multiclass_prob" else None,
            weighted_support=w_n,
            weighted_denominator=w_n if kind == "multiclass_prob" else None,
            reason=None if kind == "multiclass_prob" else HARD_REASON,
        )
    if kind == "multiclass_prob" and prob_arr is not None:
        leaderboard["log_loss"] = _metric(
            "log_loss",
            core["log_loss"],
            support=n,
            denominator=n,
            weighted_support=w_n,
            weighted_denominator=w_n,
            direction="lower",
            unit="unitless",
        )
        leaderboard["brier"] = _metric(
            "brier",
            core["brier"],
            support=n,
            denominator=n,
            weighted_support=w_n,
            weighted_denominator=w_n,
            direction="lower",
            unit="unitless",
        )
        auc_mean, auc_reason = _mean_defined(auc_vals, auc_excl)
        ap_mean, ap_reason = _mean_defined(ap_vals, ap_excl)
        leaderboard["roc_auc"] = _metric(
            "roc_auc",
            auc_mean,
            support=n,
            denominator=n,
            weighted_support=w_n,
            weighted_denominator=w_n,
            reason=auc_reason,
        )
        leaderboard["average_precision"] = _metric(
            "average_precision",
            ap_mean,
            support=n,
            denominator=n,
            weighted_support=w_n,
            weighted_denominator=w_n,
            reason=ap_reason,
        )
        conf_cal = calibration(
            (pred == truth).astype(np.bool_),
            np.max(prob_arr, axis=1),
            kind="prob",
            strategy=calibration_strategy,
            bins=calibration_bins,
            weights=w,
        )
    else:
        for mid in ("log_loss", "brier"):
            leaderboard[mid] = _metric(
                mid,
                None,
                support=n,
                denominator=None,
                weighted_support=w_n,
                weighted_denominator=None,
                direction="lower",
                unit="unitless",
                reason=HARD_REASON,
            )
        for mid in ("roc_auc", "average_precision"):
            leaderboard[mid] = _metric(
                mid,
                None,
                support=n,
                denominator=None,
                weighted_support=w_n,
                weighted_denominator=None,
                reason=HARD_REASON,
            )
        conf_cal = calibration(
            np.zeros(n, dtype=np.bool_),
            np.zeros(n, dtype=np.float64),
            kind="hard",
            strategy=calibration_strategy,
            bins=calibration_bins,
        )

    trend_res = multiclass_trends(
        truth,
        pred,
        prob_arr,
        times,
        num_classes=num_classes,
        kind=kind,
        period=period,
        weights=w,
    )
    return MulticlassBundle(
        confusion=confusion,
        leaderboard=leaderboard,
        per_class=tuple(per_class_rows),
        calibration=MulticlassCalibration(confidence=conf_cal, ovr=ovr_cal),
        trends=trend_res,
    )
