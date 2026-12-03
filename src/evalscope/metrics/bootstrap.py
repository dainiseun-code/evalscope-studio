"""Conditional, shared-draw uncertainty for binary evaluation.

NaNs in private replicate vectors denote undefined draws; only finite statistics
or explained nulls are copied into the public report.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..models import Interval, MetricEstimate
from .classification import LOG_EPSILON

if TYPE_CHECKING:
    from ..evaluation import AnalysisContext

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
Replicates = dict[str, dict[str, Floats]]

_DECISION = ("accuracy", "precision", "recall", "specificity", "f1", "alert_rate")
_PROB = ("roc_auc", "average_precision", "brier", "log_loss", "ece")
_REGRESSION = ("mae", "rmse", "r2", "bias", "median_abs_error")


def _group_ids(groups: ArrayLike | None, n: int) -> Ints | None:
    if groups is None:
        return None
    a = np.asarray(groups)
    if a.shape != (n,):
        raise ValueError("groups must align with truth")
    return np.unique(a, return_inverse=True)[1].astype(np.int64, copy=False)


def _unit_draws(y: NDArray[np.bool_], g: Ints | None, rounds: int, seed: int) -> Iterator[Ints]:
    rng = np.random.default_rng(seed)
    if g is not None:
        ng = int(np.max(g)) + 1
        for _ in range(rounds):
            yield np.bincount(rng.integers(ng, size=ng), minlength=ng)
    else:
        strata = tuple(ix for ix in (np.flatnonzero(~y), np.flatnonzero(y)) if ix.size)
        for _ in range(rounds):
            weights = np.empty(y.size, dtype=np.int64)
            for ix in strata:
                weights[ix] = np.bincount(rng.integers(ix.size, size=ix.size), minlength=ix.size)
            yield weights


def draw_weights(y: ArrayLike, groups: ArrayLike | None, rounds: int, seed: int) -> Iterator[Ints]:
    """Yield one aligned, full-row integer multiplicity vector per draw."""
    labels = np.asarray(y, dtype=np.bool_)
    if labels.ndim != 1 or not labels.size or rounds < 0:
        raise ValueError("expected nonempty binary truth and nonnegative rounds")
    ids = _group_ids(groups, labels.size)
    for w in _unit_draws(labels, ids, rounds, seed):
        yield w if ids is None else w[ids]


def order_bounds(draws: ArrayLike, level: float = 0.95) -> tuple[float, float] | None:
    if not 0 < level < 1:
        raise ValueError("interval level must be in (0,1)")
    a = np.asarray(draws, dtype=np.float64)
    valid = a[np.isfinite(a)]
    tail = (1 - Decimal(str(level))) * (valid.size + 1) / 2
    k = int(tail.to_integral_value(rounding=ROUND_CEILING)) - 1
    if k < 1:
        return None
    low, high = k - 1, valid.size - k
    valid.partition((low, high))
    return float(valid[low]), float(valid[high])


def paired_p(draws: ArrayLike) -> float | None:
    a = np.asarray(draws, dtype=np.float64)
    valid = a[np.isfinite(a)]
    if not valid.size:
        return None
    lesser = min(np.count_nonzero(valid <= 0), np.count_nonzero(valid >= 0))
    return min(1.0, 2 * (1 + lesser) / (1 + valid.size))


def summarize(
    estimate: MetricEstimate,
    draws: ArrayLike,
    *,
    level: float,
    rounds: int,
    seed: int,
    method: str,
    paired: bool = False,
) -> MetricEstimate:
    valid = int(np.count_nonzero(np.isfinite(np.asarray(draws, dtype=np.float64))))
    reason = None
    interval = None
    p = None
    if estimate.value is None:
        reason = estimate.reason or "estimate_unavailable"
    elif valid < max(50, (4 * rounds + 4) // 5):
        reason = "insufficient_valid_draws"
    elif (ends := order_bounds(draws, level)) is None:
        reason = "insufficient_order_statistic_resolution"
    else:
        interval = Interval(
            lower=ends[0], upper=ends[1], level=level, method=method, valid_draws=valid
        )
        if paired:
            p = paired_p(draws)
    return estimate.model_copy(
        update=dict(
            interval=interval,
            p_value=p,
            valid_draws=valid,
            requested_draws=rounds,
            seed=seed,
            uncertainty_reason=reason,
        )
    )


def _unit_draws_unstratified(n: int, g: Ints | None, rounds: int, seed: int) -> Iterator[Ints]:
    rng = np.random.default_rng(seed)
    units = n if g is None else int(np.max(g)) + 1
    for _ in range(rounds):
        yield np.bincount(rng.integers(units, size=units), minlength=units)


@dataclass
class _Kernel:
    # Dense additive unit summaries only when small. Otherwise linear row vectors.
    table: Floats | None
    group: Ints | None
    obs_weights: Floats | None
    cells: Ints
    bins: Ints
    bias: Floats
    brier: Floats
    loss: Floats
    ranked_units: Ints | None
    ranked_y: NDArray[np.bool_] | None
    ranked_obs_w: Floats | None
    starts: Ints | None


def _kernel(ctx: AnalysisContext, name: str, g: Ints | None, units: int) -> _Kernel:
    y, pred = ctx.dataset.y, ctx.masks[name]
    obs_w = ctx.dataset.weights
    cells = y.astype(np.int64) * 2 + pred  # TN, FP, FN, TP
    rk = ctx.prepared.get(name)
    bins = np.empty(0, dtype=np.int64)
    bias = br = ll = np.empty(0)
    ranked = ry = ranked_w = starts = None
    bin_count = 0
    if rk is not None:
        s = ctx.dataset.scores[name]
        edges = np.arange(1, ctx.config.calibration_bins) / ctx.config.calibration_bins
        bins = np.searchsorted(edges, s, side="right")
        bin_count = ctx.config.calibration_bins
        bias = s - y
        br = bias * bias
        clipped = np.clip(s, LOG_EPSILON, 1 - LOG_EPSILON)
        ll = -np.where(y, np.log(clipped), np.log1p(-clipped))
        ranked = rk.order if g is None else g[rk.order]
        ry = y[rk.order]
        ranked_w = obs_w[rk.order] if obs_w is not None else None
        starts = None if rk.starts.size == y.size else rk.starts
    cols = 6 + bin_count
    table = None
    if units * cols <= 1_000_000 and (units <= 4096 or units * 2 < y.size):
        ids = np.arange(y.size) if g is None else g
        table = np.zeros((units, cols))
        if obs_w is None:
            table[:, :4] = np.bincount(ids * 4 + cells, minlength=units * 4).reshape(units, 4)
            if rk is not None:
                table[:, 4] = np.bincount(ids, weights=br, minlength=units)
                table[:, 5] = np.bincount(ids, weights=ll, minlength=units)
                table[:, 6:] = np.bincount(
                    ids * bin_count + bins, weights=bias, minlength=units * bin_count
                ).reshape(units, bin_count)
        else:
            table[:, :4] = np.bincount(ids * 4 + cells, weights=obs_w, minlength=units * 4).reshape(
                units, 4
            )
            if rk is not None:
                table[:, 4] = np.bincount(ids, weights=obs_w * br, minlength=units)
                table[:, 5] = np.bincount(ids, weights=obs_w * ll, minlength=units)
                table[:, 6:] = np.bincount(
                    ids * bin_count + bins, weights=obs_w * bias, minlength=units * bin_count
                ).reshape(units, bin_count)
    return _Kernel(table, g, obs_w, cells, bins, bias, br, ll, ranked, ry, ranked_w, starts)


def _totals(k: _Kernel, weights: Ints) -> Floats:
    if k.table is not None:
        return weights.astype(np.float64) @ k.table
    n_bins = int(np.max(k.bins)) + 1 if k.bins.size else 0
    totals = np.empty((len(weights), 6 + n_bins))
    for i, w in enumerate(weights):
        row = w if k.group is None else w[k.group]
        eff = row.astype(np.float64) if k.obs_weights is None else row * k.obs_weights
        totals[i, :4] = np.bincount(k.cells, weights=eff, minlength=4)
        if n_bins:
            totals[i, 4] = np.einsum("i,i->", eff, k.brier)
            totals[i, 5] = np.einsum("i,i->", eff, k.loss)
            totals[i, 6:] = np.bincount(k.bins, weights=eff * k.bias, minlength=n_bins)
    return totals


def _ranks(k: _Kernel, w: Ints, pos: Floats, neg: Floats) -> tuple[Floats, Floats]:
    assert k.ranked_units is not None and k.ranked_y is not None
    # Unit multiplicities gathered in pre-sorted order; grouping both class mass
    # and total mass before prefixes gives half credit (AUC) and step AP at ties.
    mass = np.ascontiguousarray(w[:, k.ranked_units], dtype=np.float64)
    if k.ranked_obs_w is not None:
        mass *= k.ranked_obs_w
    events = mass * k.ranked_y
    if k.starts is not None:
        mass = np.add.reduceat(mass, k.starts, axis=1)
        events = np.add.reduceat(events, k.starts, axis=1)
    cp = events.cumsum(axis=1)
    cum = mass.cumsum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = np.einsum("ij,ij->i", events, cp / np.where(cum > 0, cum, 1.0)) / pos
        auc = np.einsum("ij,ij->i", mass - events, cp - 0.5 * events) / (pos * neg)
    ap[(pos <= 0) | (neg <= 0)] = np.nan
    auc[(pos <= 0) | (neg <= 0)] = np.nan
    return auc, ap


def _bootstrap_regression(ctx: AnalysisContext, g: Ints | None, units: int) -> Replicates:
    y = ctx.dataset.target_values
    obs_w = ctx.dataset.weights
    rounds = ctx.config.bootstrap_rounds
    out: Replicates = {
        name: {m: np.full(rounds, np.nan) for m in _REGRESSION} for name in ctx.points
    }
    if g is not None and units < 2:
        return out
    models_data: dict[str, tuple[Floats, Floats, Floats, Ints, Floats]] = {}
    for name in out:
        r = ctx.dataset.scores[name] - y
        abs_r = np.abs(r)
        order = np.argsort(abs_r, kind="stable")
        models_data[name] = (r, abs_r, r * r, order, abs_r[order])

    gen = _unit_draws_unstratified(y.size, g, rounds, ctx.config.seed)
    batch_size = min(64, max(1, 500_000 // y.size))
    for start in range(0, rounds, batch_size):
        unit_mult = np.stack(list(islice(gen, batch_size)))
        row_mult = unit_mult if g is None else unit_mult[:, g]
        eff_w = row_mult.astype(np.float64) if obs_w is None else row_mult * obs_w
        w_sum = eff_w.sum(axis=1)
        valid_w = w_sum > 0.0
        safe_w = np.where(valid_w, w_sum, 1.0)
        y_bar = (eff_w @ y) / safe_w
        sst = (eff_w @ (y * y)) - w_sum * (y_bar * y_bar)

        sl = slice(start, start + len(unit_mult))
        for name, (r, abs_r, sq_r, order, sorted_abs) in models_data.items():
            rep = out[name]
            mae_draw = (eff_w @ abs_r) / safe_w
            mse_draw = (eff_w @ sq_r) / safe_w
            bias_draw = (eff_w @ r) / safe_w
            with np.errstate(divide="ignore", invalid="ignore"):
                r2_draw = np.where(sst > 0.0, 1.0 - (eff_w @ sq_r) / sst, np.nan)
            mae_draw[~valid_w] = np.nan
            rmse_draw = np.where(valid_w, np.sqrt(np.maximum(mse_draw, 0.0)), np.nan)
            bias_draw[~valid_w] = np.nan
            r2_draw[~valid_w] = np.nan
            rep["mae"][sl] = mae_draw
            rep["rmse"][sl] = rmse_draw
            rep["bias"][sl] = bias_draw
            rep["r2"][sl] = r2_draw

            # Weighted median per draw using pre-sorted absolute residuals.
            ordered_w = eff_w[:, order]
            med = np.full(len(unit_mult), np.nan)
            for i in range(len(unit_mult)):
                if not valid_w[i]:
                    continue
                cum = np.cumsum(ordered_w[i])
                half = 0.5 * cum[-1]
                idx = int(np.searchsorted(cum, half, side="left"))
                idx = min(idx, sorted_abs.size - 1)
                if cum[idx] == half and idx + 1 < sorted_abs.size:
                    med[i] = 0.5 * (sorted_abs[idx] + sorted_abs[idx + 1])
                else:
                    med[i] = sorted_abs[idx]
            rep["median_abs_error"][sl] = med
    return out


def bootstrap_metrics(context: AnalysisContext) -> Replicates:
    """Aligned replicate vectors, never an array of draws × rows × models."""
    ctx = context
    if ctx.dataset.metadata.task == "regression":
        y_reg = ctx.dataset.target_values
        g = _group_ids(ctx.dataset.groups, y_reg.size)
        units = y_reg.size if g is None else int(np.max(g)) + 1
        return _bootstrap_regression(ctx, g, units)
    y = ctx.dataset.y
    rounds = ctx.config.bootstrap_rounds
    g = _group_ids(ctx.dataset.groups, y.size)
    units = y.size if g is None else int(np.max(g)) + 1
    out: Replicates = {}
    for name, point in ctx.points.items():
        value = "expected_cost" if point.objective == "cost" else "expected_payoff"
        out[name] = {m: np.full(rounds, np.nan) for m in (*_DECISION, value, *_PROB)}
    if g is not None and units < 2:
        return out
    kernels = {name: _kernel(ctx, name, g, units) for name in out}
    gen = _unit_draws(y, g, rounds, ctx.config.seed)
    batch_size = min(64, max(1, 500_000 // y.size))
    for start in range(0, rounds, batch_size):
        weights = np.stack(list(islice(gen, batch_size)))
        sl = slice(start, start + len(weights))
        for name, k in kernels.items():
            sums = _totals(k, weights)
            tn, fp, fn, tp = sums[:, :4].T
            pos, neg, alerts = fn + tp, tn + fp, tp + fp
            n = pos + neg
            r = out[name]
            with np.errstate(divide="ignore", invalid="ignore"):
                r["accuracy"][sl] = (tp + tn) / n
                r["precision"][sl] = tp / alerts
                r["recall"][sl] = tp / pos
                r["specificity"][sl] = tn / neg
                r["f1"][sl] = 2 * tp / (alerts + pos)
                r["alert_rate"][sl] = alerts / n
                point = ctx.points[name]
                c = point.costs
                value = "expected_cost" if point.objective == "cost" else "expected_payoff"
                r[value][sl] = (tp / n) * c.tp + (fp / n) * c.fp + (fn / n) * c.fn + (tn / n) * c.tn
                if k.ranked_units is not None:
                    r["brier"][sl] = sums[:, 4] / n
                    r["log_loss"][sl] = sums[:, 5] / n
                    r["ece"][sl] = np.abs(sums[:, 6:]).sum(axis=1) / n
                    r["roc_auc"][sl], r["average_precision"][sl] = _ranks(k, weights, pos, neg)
    return out
