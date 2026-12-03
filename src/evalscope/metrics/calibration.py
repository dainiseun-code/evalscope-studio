"""Reliability summaries; no fitted or post-hoc adjusted forecasts."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..chartdata import Calibration, CalibrationBin, Histogram, Murphy


def _inputs(y: ArrayLike, scores: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    labels = np.asarray(y, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or p.shape != labels.shape:
        raise ValueError("truth and scores must be aligned vectors")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("truth must be binary")
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("scores must be finite probabilities")
    return labels, p


def signed_bias(
    y: ArrayLike, scores: ArrayLike, mask: ArrayLike, *, weights: ArrayLike | None = None
) -> float | None:
    """Mean forecast minus observed rate among selected verification members."""
    labels, p = _inputs(y, scores)
    selected = np.asarray(mask, dtype=np.bool_)
    if selected.shape != labels.shape:
        raise ValueError("selection mask must be aligned with truth")
    if not selected.any():
        return None
    if weights is None:
        return float(np.mean(p[selected] - labels[selected]))
    w = np.asarray(weights, dtype=np.float64)
    ws = w[selected]
    total = float(np.sum(ws))
    return float(np.sum(ws * (p[selected] - labels[selected])) / total) if total > 0 else None


def _murphy(
    n: NDArray[np.int64] | NDArray[np.float64],
    means: NDArray[np.float64],
    rates: NDArray[np.float64],
    base: float,
) -> Murphy:
    weights = n / n.sum()
    rel = float(weights @ np.square(means - rates))
    res = float(weights @ np.square(rates - base))
    unc = base * (1 - base)
    # Compute forecast loss directly to avoid cancellation near perfect predictions.
    brier = float(weights @ (rates * (1 - means) ** 2 + (1 - rates) * means**2))
    return Murphy(reliability=rel, resolution=res, uncertainty=unc, brier=brier)


def calibration(
    y: ArrayLike,
    scores: ArrayLike,
    *,
    kind: str = "prob",
    strategy: str = "uniform",
    bins: int = 10,
    weights: ArrayLike | None = None,
) -> Calibration:
    if bins < 1:
        raise ValueError("expected uniform or quantile strategy and a positive bin count")
    if strategy == "uniform":
        which: Literal["uniform", "quantile"] = "uniform"
    elif strategy == "quantile":
        which = "quantile"
    else:
        raise ValueError("unknown calibration strategy")
    if kind == "hard":
        return Calibration(strategy=which, reason="Hard predictions only — probability required.")
    if kind != "prob":
        raise ValueError("unknown model kind")
    labels, p = _inputs(y, scores)
    if not len(labels):
        return Calibration(strategy=which, reason="No observations.")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != labels.shape or np.any(w < 0) or float(np.sum(w)) <= 0):
        raise ValueError("weights must align with truth and have positive total")

    edges = np.arange(bins + 1) / bins
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, edges))
        if edges.size == 1:
            edges = np.repeat(edges, 2)
    membership = np.searchsorted(edges[1:-1], p, side="right")
    nbins = len(edges) - 1
    raw_n = np.bincount(membership, minlength=nbins)
    raw_pos = np.bincount(membership[labels == 1], minlength=nbins)
    if w is None:
        w_bin = raw_n.astype(np.float64)
        w_pos = raw_pos.astype(np.float64)
        means = np.bincount(membership, weights=p, minlength=nbins) / np.maximum(raw_n, 1)
        rates = w_pos / np.maximum(raw_n, 1)
        occupied = raw_n > 0
        base = float(labels.mean())
        values, inv, sizes_int = np.unique(p, return_inverse=True, return_counts=True)
        sizes = sizes_int.astype(np.float64)
        exact_rates = np.bincount(inv, weights=labels) / sizes
        total_w = float(len(labels))
    else:
        w_bin = np.bincount(membership, weights=w, minlength=nbins)
        w_pos = np.bincount(membership[labels == 1], weights=w[labels == 1], minlength=nbins)
        occupied = w_bin > 0
        denom = np.where(occupied, w_bin, 1.0)
        means = np.bincount(membership, weights=w * p, minlength=nbins) / denom
        rates = w_pos / denom
        total_w = float(np.sum(w))
        base = float(np.sum(w * labels) / total_w)
        values, inv = np.unique(p, return_inverse=True)
        sizes = np.bincount(inv, weights=w)
        exact_rates = np.bincount(inv, weights=w * labels) / np.where(sizes > 0, sizes, 1.0)

    gaps = np.abs(means - rates)
    return Calibration(
        strategy=which,
        bins=tuple(
            CalibrationBin(
                left=float(edges[i]),
                right=float(edges[i + 1]),
                count=int(raw_n[i]),
                mean_score=float(means[i]) if occupied[i] else None,
                observed_rate=float(rates[i]) if occupied[i] else None,
            )
            for i in range(nbins)
        ),
        ece=float(w_bin @ gaps / total_w),
        mce=float(gaps[occupied].max()),
        exact=_murphy(sizes, values, exact_rates, base),
        binned=_murphy(w_bin, means, rates, base),
        histogram=Histogram(
            edges=tuple(map(float, edges)),
            positive=tuple(map(int, raw_pos)),
            negative=tuple(map(int, raw_n - raw_pos)),
        ),
    )
