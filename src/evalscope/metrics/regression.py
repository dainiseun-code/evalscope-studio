"""Point estimates, parity/residual-QQ plots, and UTC trends for regression."""

from __future__ import annotations

from datetime import datetime, timedelta
from math import sqrt
from statistics import NormalDist

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from ..chartdata import ParitySummary, ResidualQQ, TrendPeriod, Trends
from ..models import MetricEstimate

_INTERVAL = {"day": "1d", "week": "1w", "month": "1mo"}
_QQ_POINTS = 101
_PARITY_BINS = 12


def _weighted_median(values: NDArray[np.float64], weights: NDArray[np.float64] | None) -> float:
    if weights is None:
        return float(np.median(values))
    pos = weights > 0
    v = values[pos]
    w = weights[pos]
    order = np.argsort(v, kind="stable")
    vs = v[order]
    ws = w[order]
    cum = np.cumsum(ws)
    half = 0.5 * cum[-1]
    idx = int(np.searchsorted(cum, half, side="left"))
    idx = min(idx, vs.size - 1)
    if cum[idx] == half and idx + 1 < vs.size:
        return float(0.5 * (vs[idx] + vs[idx + 1]))
    return float(vs[idx])


def _parity_summary(
    y: NDArray[np.float64],
    pred: NDArray[np.float64],
    scatter_indices: NDArray[np.intp],
) -> ParitySummary:
    lo = float(min(np.min(y), np.min(pred)))
    hi = float(max(np.max(y), np.max(pred)))
    points = (
        tuple((float(y[i]), float(pred[i])) for i in scatter_indices)
        if scatter_indices.size
        else ()
    )
    span = hi - lo
    if span == 0.0:
        x_edges = np.array([lo - 0.5, hi + 0.5], dtype=np.float64)
        y_edges = x_edges
    else:
        x_edges = np.linspace(lo, hi, _PARITY_BINS + 1)
        y_edges = x_edges
    counts, _, _ = np.histogram2d(y, pred, bins=(x_edges, y_edges))
    return ParitySummary(
        points=points,
        bins=tuple(tuple(int(c) for c in row) for row in counts),
        x_edges=tuple(float(v) for v in x_edges),
        y_edges=tuple(float(v) for v in y_edges),
        min_val=lo,
        max_val=hi,
    )


def _residual_qq(residuals: NDArray[np.float64], weights: NDArray[np.float64] | None) -> ResidualQQ:
    n = residuals.size
    if n == 0:
        return ResidualQQ()
    if weights is None:
        mean = float(np.mean(residuals))
        sd = float(np.std(residuals))
        z_res = (residuals - mean) / sd if sd > 0.0 else np.zeros_like(residuals)
        m = min(n, _QQ_POINTS)
        probs = (np.arange(1, m + 1) - 0.5) / m
        observed = np.quantile(z_res, probs)
    else:
        pos = weights > 0
        r = residuals[pos]
        w = weights[pos]
        w_sum = float(np.sum(w))
        mean = float(np.sum(w * r) / w_sum)
        var = float(np.sum(w * (r - mean) ** 2) / w_sum)
        sd = sqrt(var) if var > 0.0 else 0.0
        z_res = (r - mean) / sd if sd > 0.0 else np.zeros_like(r)
        order = np.argsort(z_res, kind="stable")
        zs = z_res[order]
        ws = w[order]
        cdf = (np.cumsum(ws) - 0.5 * ws) / w_sum
        m = min(zs.size, _QQ_POINTS)
        probs = (np.arange(1, m + 1) - 0.5) / m
        observed = np.interp(probs, cdf, zs)
    nd = NormalDist()
    theoretical = tuple(float(nd.inv_cdf(float(p))) for p in probs)
    return ResidualQQ(
        theoretical=theoretical,
        observed=tuple(float(v) for v in observed),
    )


def regress(
    y: ArrayLike,
    predictions: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    scatter_indices: NDArray[np.intp] | None = None,
) -> tuple[dict[str, MetricEstimate], ParitySummary, ResidualQQ]:
    """Compute regression metrics with residual = prediction - truth."""
    truth = np.asarray(y, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.float64)
    if truth.ndim != 1 or pred.shape != truth.shape or not truth.size:
        raise ValueError("expected nonempty aligned continuous truth and predictions")
    n = truth.size
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != truth.shape or np.any(w < 0) or float(np.sum(w)) <= 0):
        raise ValueError("weights must align with truth and have positive total")
    w_sum = float(np.sum(w)) if w is not None else None

    residuals = pred - truth
    abs_err = np.abs(residuals)
    sq_err = residuals * residuals

    if w is None:
        mae = float(np.mean(abs_err))
        rmse = sqrt(float(np.mean(sq_err)))
        bias = float(np.mean(residuals))
        y_mean = float(np.mean(truth))
        sse = float(np.sum(sq_err))
        sst = float(np.sum((truth - y_mean) ** 2))
    else:
        assert w_sum is not None
        mae = float(np.sum(w * abs_err) / w_sum)
        rmse = sqrt(float(np.sum(w * sq_err) / w_sum))
        bias = float(np.sum(w * residuals) / w_sum)
        y_mean = float(np.sum(w * truth) / w_sum)
        sse = float(np.sum(w * sq_err))
        sst = float(np.sum(w * (truth - y_mean) ** 2))

    med_ae = _weighted_median(abs_err, w)
    r2_val: float | None = 1.0 - sse / sst if sst > 0.0 else None
    r2_reason = None if r2_val is not None else "Zero truth variance."

    out: dict[str, MetricEstimate] = {}

    def add(
        name: str,
        value: float | None,
        *,
        direction: str,
        reason: str | None = None,
    ) -> None:
        out[name] = MetricEstimate(
            metric_id=name,
            value=value,
            unit="unitless",
            direction=direction,  # type: ignore[arg-type]
            support=n,
            denominator=n,
            weighted_support=w_sum,
            weighted_denominator=w_sum,
            reason=reason,
        )

    add("mae", mae, direction="lower")
    add("rmse", rmse, direction="lower")
    add("r2", r2_val, direction="higher", reason=r2_reason)
    add("bias", bias, direction="neither")
    add("median_abs_error", med_ae, direction="lower")

    idx = np.empty(0, dtype=np.intp) if scatter_indices is None else scatter_indices
    parity = _parity_summary(truth, pred, idx)
    qq = _residual_qq(residuals, w)
    return out, parity, qq


def regression_trends(
    y: ArrayLike,
    predictions: ArrayLike,
    times: pl.Series | None,
    *,
    weights: ArrayLike | None = None,
    period: str = "auto",
) -> Trends:
    if period != "auto" and period not in _INTERVAL:
        raise ValueError("period must be auto, day, week or month")
    if times is None:
        return Trends(period=period, invalid_times=0, reason="No time column mapped.")
    truth = np.asarray(y, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.float64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if len(times) != len(truth) or pred.shape != truth.shape:
        raise ValueError("time and prediction vectors must align with truth")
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
    residuals = pred - truth
    periods: list[TrendPeriod] = []
    for instant, idx in grouped.sort("start").iter_rows():
        start = instant.isoformat()
        res_slice = residuals[idx]
        if w is None:
            mae_val = float(np.mean(np.abs(res_slice)))
            rmse_val = sqrt(float(np.mean(res_slice * res_slice)))
            bias_val = float(np.mean(res_slice))
            w_sum = None
        else:
            w_slice = w[idx]
            wt = float(np.sum(w_slice))
            w_sum = wt
            if wt > 0.0:
                mae_val = float(np.sum(w_slice * np.abs(res_slice)) / wt)
                rmse_val = sqrt(float(np.sum(w_slice * res_slice * res_slice) / wt))
                bias_val = float(np.sum(w_slice * res_slice) / wt)
            else:
                mae_val = rmse_val = bias_val = 0.0
        periods.append(
            TrendPeriod(
                start=start,
                count=len(idx),
                mae=mae_val,
                rmse=rmse_val,
                bias=bias_val,
                weight_sum=w_sum,
            )
        )
    return Trends(period=period, periods=tuple(periods), invalid_times=invalid)
