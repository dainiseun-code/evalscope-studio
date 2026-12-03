"""UTC-calendar trends evaluated with the already-selected population decision mask."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score

from ..chartdata import TrendPeriod, Trends
from .calibration import _inputs

_INTERVAL = {"day": "1d", "week": "1w", "month": "1mo"}


def trends(
    y: ArrayLike,
    scores: ArrayLike,
    mask: ArrayLike,
    times: pl.Series | None,
    *,
    kind: str = "prob",
    period: str = "auto",
    weights: ArrayLike | None = None,
) -> Trends:
    if period != "auto" and period not in _INTERVAL:
        raise ValueError("period must be auto, day, week or month")
    if kind not in ("hard", "prob"):
        raise ValueError("unknown model kind")
    if times is None:
        return Trends(period=period, invalid_times=0, reason="No time column mapped.")
    labels, p = _inputs(y, scores)
    decision = np.asarray(mask, dtype=np.bool_)
    if len(times) != len(labels) or decision.shape != labels.shape:
        raise ValueError("time and decision vectors must align with truth")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != labels.shape or np.any(w < 0) or float(np.sum(w)) <= 0):
        raise ValueError("weights must align with truth and have positive total")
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
    interval = _INTERVAL[period]
    bucket = utc.dt.truncate(interval).rename("start")
    grouped = (
        bucket.to_frame().with_row_index("row").drop_nulls().group_by("start").agg(pl.col("row"))
    )
    # Do not invent zero-prevalence data in calendar gaps (or expand sparse
    # timestamps into potentially millions of empty periods).
    periods: list[TrendPeriod] = []
    for instant, idx in grouped.sort("start").iter_rows():
        start = instant.isoformat()
        truth, active = labels[idx], decision[idx]
        values = p[idx]
        if w is None:
            n_pos = int(truth.sum())
            denominator = n_pos + int(active.sum())
            discriminates = kind == "prob" and 0 < n_pos < len(idx)
            periods.append(
                TrendPeriod(
                    start=start,
                    count=len(idx),
                    prevalence=n_pos / len(idx),
                    mean_score=float(values.mean()) if kind == "prob" else None,
                    roc_auc=float(roc_auc_score(truth, values)) if discriminates else None,
                    average_precision=float(average_precision_score(truth, values))
                    if discriminates
                    else None,
                    f1=2 * float(truth[active].sum()) / denominator if denominator else None,
                )
            )
        else:
            w_slice = w[idx]
            wt = float(np.sum(w_slice))
            w_pos = float(np.sum(w_slice * truth))
            w_act = float(np.sum(w_slice * active))
            w_tp = float(np.sum(w_slice[active & (truth == 1)]))
            w_neg = wt - w_pos
            discriminates = kind == "prob" and w_pos > 0 and w_neg > 0
            denom = w_pos + w_act
            periods.append(
                TrendPeriod(
                    start=start,
                    count=len(idx),
                    prevalence=w_pos / wt if wt > 0 else None,
                    mean_score=float(np.sum(w_slice * values) / wt)
                    if kind == "prob" and wt > 0
                    else None,
                    roc_auc=float(roc_auc_score(truth, values, sample_weight=w_slice))
                    if discriminates
                    else None,
                    average_precision=float(
                        average_precision_score(truth, values, sample_weight=w_slice)
                    )
                    if discriminates
                    else None,
                    f1=2 * w_tp / denom if denom > 0 else None,
                    weight_sum=wt,
                )
            )
    return Trends(period=period, periods=tuple(periods), invalid_times=invalid)
