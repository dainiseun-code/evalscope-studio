"""Verification-only inference over a frozen family of overlapping rules."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from math import sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import fisher_exact

from ..config import EvalConfig
from ..models import Interval
from .bootstrap import order_bounds

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
_EPS = np.finfo(np.float64).eps


@dataclass(frozen=True, slots=True)
class Evidence:
    support: int
    complement: int
    baseline: float | None
    mean: float | None
    lift: float | None
    rate_interval: Interval | None
    lift_interval: Interval | None
    p_value: float | None
    q_value: float
    valid_draws: int
    effective_slice_groups: float | None
    effective_complement_groups: float | None
    reasons: tuple[str, ...]
    verified: bool
    method: str
    weighted_support: float | None = None
    weighted_complement: float | None = None


def bh_adjust(p: ArrayLike) -> Floats:
    """Adjust *all* frozen hypotheses; nonfinite values are untestable (effective p=1)."""
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or np.any((a < 0) | (a > 1)):
        raise ValueError("expected a vector of p-values")
    a = np.where(np.isfinite(a), a, 1.0)
    order = np.argsort(a, kind="stable")
    out = np.empty_like(a)
    ranked = np.minimum(1.0, a.size * a[order] / np.arange(1, a.size + 1))
    out[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return out


def wilson(successes: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    if not 0 <= successes <= n or not 0 < level < 1:
        raise ValueError("invalid Wilson count or level")
    if not n:
        return None
    z = 1.96 if level == 0.95 else -NormalDist().inv_cdf((1 - level) / 2)
    p = successes / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if successes == 0 else mid - radius, 1.0 if successes == n else mid + radius)


def _interval(
    bounds: tuple[float, float] | None, level: float, method: str, n: int | None = None
) -> Interval | None:
    if bounds is None:
        return None
    return Interval(lower=bounds[0], upper=bounds[1], level=level, method=method, valid_draws=n)


def _kish(counts: Floats) -> float:
    total = float(np.sum(counts))
    return total**2 / float(counts @ counts) if total else 0.0


@dataclass
class _DrawStat:
    i: int
    vectors: Floats
    se: float
    success: int
    means: Floats
    contrasts: Floats
    tail_correction: int = 0


class _ExactTail:
    """Resolve ambiguous T* >= Tobs comparisons using integer arithmetic.

    Each stored binary64 is an integer on a common dyadic lattice. Its scale
    cancels from t. Coalesce identical cluster summaries (including sizes),
    retaining copy multiplicities in the residual sum of squares.
    """

    def __init__(self, a: Floats, mask: ArrayLike, ids: Ints, g: int):
        ratios = [float(v).as_integer_ratio() for v in a]
        den = max(q for _, q in ratios)
        sums = [[0, 0, 0, 0] for _ in range(g)]
        for (p, q), inside, group in zip(ratios, np.asarray(mask), ids, strict=True):
            row = sums[group]
            value = p * (den // q)
            row[2] += 1
            row[3] += value
            if inside:
                row[0] += 1
                row[1] += value
        unique: dict[tuple[int, ...], int] = {}
        self.codes = np.array([unique.setdefault(tuple(s), len(unique)) for s in sums])
        self.cells = tuple(unique)
        self.observed = self._terms(np.bincount(self.codes).tolist())

    def _terms(self, w: list[int]) -> tuple[int, int, int]:
        ns, ss, n, s = (
            sum(v * row[j] for v, row in zip(w, self.cells, strict=True)) for j in range(4)
        )
        # Lift = k/d; variance without the shared G/(G-1) factor = r/d^4.
        k, d = ss * n - s * ns, ns * n
        r = sum(
            v * ((b * ns - a * ss) * n * n - (f * n - c * s) * ns * ns) ** 2
            for v, (a, b, c, f) in zip(w, self.cells, strict=True)
        )
        return k, d, r

    def includes(self, w: Floats) -> bool:
        k, d, r = self._terms(np.bincount(self.codes, weights=w).astype(np.int64).tolist())
        ko, do, ro = self.observed
        # Compare x/sqrt(r) >= y/sqrt(ro) without taking rounded square roots.
        x, y = (k * do - ko * d) * d, ko * do * do
        if (x < 0) != (y < 0):
            return x >= 0
        delta = x * x * ro - y * y * r
        return delta >= 0 if x >= 0 else delta <= 0


def _weights(
    units: int, rounds: int, seed: int, frequencies: Ints | None
) -> Iterator[tuple[slice, Floats]]:
    rng = np.random.default_rng(seed)
    size = min(128, max(1, 512_000 // units))
    for start in range(0, rounds, size):
        b = min(rounds - start, size)
        if frequencies is not None:
            n = int(frequencies.sum())
            w = rng.multinomial(n, frequencies / n, size=b).astype(np.float64)
        else:
            draws = rng.integers(units, size=(b, units))
            draws += np.arange(b)[:, None] * units
            w = np.bincount(draws.ravel(), minlength=b * units).reshape(b, units).astype(np.float64)
        yield slice(start, start + b), w


def _compressed_rows(a: Floats, masks: Sequence[ArrayLike]) -> tuple[Ints | None, Ints | None]:
    """Exactly lump binary rows identical for *every* frozen rule, when worthwhile."""
    if a.size < 8192:
        return None, None
    bits = np.empty((a.size, (len(masks) + 8) // 8), dtype=np.uint8)
    bits.fill(0)
    bits[:, 0] = a.astype(np.uint8)
    for j, mask in enumerate(masks, 1):
        bits[:, j // 8] |= np.asarray(mask, dtype=np.uint8) << (j % 8)
    keys = bits.view(np.dtype((np.void, bits.shape[1]))).ravel()
    _, rows, counts = np.unique(keys, return_index=True, return_counts=True)
    if rows.size * 4 >= a.size:
        return None, None
    # Stable RNG category order even if the same family is presented in a
    # different Discovery rank order.
    first_seen = np.argsort(rows)
    return rows[first_seen], counts[first_seen]


_PAIRS = tuple((i, j) for i in range(4) for j in range(i, 4))


def _process_tile(
    stats: list[_DrawStat],
    evidences: list[Evidence],
    grouped: bool,
    binary: bool,
    weighted: bool,
    cfg: EvalConfig,
    freqs: Ints | None,
    span: float,
    total_success: int,
    a: Floats,
    ids: Ints | None,
    masks: Sequence[ArrayLike],
) -> None:
    if not stats:
        return
    # Each candidate has four columns: normalized member count and centered sum,
    # then the same quantities for the full Verification population. Ten additional
    # second moments evaluate the replicate-specific squared residual exactly in R^4.
    g = len(stats[0].vectors)
    stride = 14 if grouped else 4
    features = np.empty((g, stride * len(stats)))
    for j, stat in enumerate(stats):
        x = stat.vectors
        features[:, j * stride : j * stride + 4] = x
        if grouped:
            for k, (u, v) in enumerate(_PAIRS, 4):
                features[:, j * stride + k] = x[:, u] * x[:, v]
    rounds = cfg.inference_rounds
    exact: dict[int, _ExactTail] = {}
    for sl, w in _weights(g, rounds, cfg.seed, freqs):
        sums = (w @ features).reshape(len(w), len(stats), stride)
        for j, stat in enumerate(stats):
            result = evidences[stat.i]
            assert result.mean is not None and result.lift is not None
            h = sums[:, j, :]
            ns, rs, nv, rv = h[:, :4].T
            with np.errstate(invalid="ignore", divide="ignore"):
                ds, dm = rs / ns, rv / nv
                stat.means[sl] = result.mean + ds
                change = ds - dm
                if not grouped:
                    stat.contrasts[sl] = result.lift + change
                    continue
                change[np.abs(change) <= 32 * _EPS * span] = 0.0
                # psi*_g = x_g @ coef for each sampled copy, not weight_g * x_g.
                coef = np.column_stack((-ds / ns, 1 / ns, dm / nv, -1 / nv))
                variance = np.zeros(len(w))
                magnitude = np.zeros(len(w))
                for k, (u, v) in enumerate(_PAIRS, 4):
                    term = h[:, k] * coef[:, u] * coef[:, v] * (1 if u == v else 2)
                    variance += term
                    magnitude += np.abs(term)
                # Never infer a positive SE from catastrophic cancellation in
                # the quadratic form. Re-evaluate marginal draws in residual space.
                unstable = (variance <= 128 * _EPS * magnitude) & (ns > 0)
                for b in np.flatnonzero(unstable):
                    psi = stat.vectors @ coef[b]
                    variance[b] = np.einsum("i,i,i->", w[b], psi, psi)
                se = np.sqrt(np.maximum(variance, 0) * g / (g - 1))
                # If all selected clusters have the same contribution, reject
                # machine-noise residuals rather than reporting enormous t-stars.
                cutoff = 64 * _EPS * span * np.sqrt(np.maximum(h[:, 4], 0)) / ns
                t = np.full(len(w), np.nan)
                np.divide(change, se, out=t, where=(se > cutoff) & (ns > 0))
                if not result.reasons and stat.se > 0 and not weighted:
                    obs = result.lift / stat.se
                    # Conservative forward-error screen for the prefix sums,
                    # difference and quadratic form. This is NOT a tolerance
                    # added to the test: inside it, compare the original data exactly.
                    err = (
                        (g + 32)
                        * _EPS
                        * (
                            1
                            + abs(obs)
                            + (np.abs(ds) + np.abs(dm)) / se
                            + np.abs(t) * magnitude / variance
                        )
                    )
                    near = np.flatnonzero(np.isfinite(t) & (np.abs(t - obs) <= err))
                    if near.size:
                        assert ids is not None
                        if j not in exact:
                            exact[j] = _ExactTail(a, masks[stat.i], ids, g)
                        for b in near:
                            stat.tail_correction += int(exact[j].includes(w[b])) - int(t[b] >= obs)
                stat.contrasts[sl] = t

    required = max(50, (4 * rounds + 4) // 5)
    level = cfg.interval_level
    for stat in stats:
        result = evidences[stat.i]
        assert result.lift is not None
        rate = result.rate_interval
        means = stat.means[np.isfinite(stat.means)]
        if (not binary or weighted) and len(means) >= required:
            rate = _interval(
                order_bounds(means, level),
                level,
                "cluster_mean_bootstrap" if grouped else "row_mean_bootstrap",
                len(means),
            )
        draws = stat.contrasts[np.isfinite(stat.contrasts)]
        valid = len(draws)
        bounds = order_bounds(draws, level) if valid >= required else None
        reasons = list(result.reasons)
        if not reasons and bounds is None:
            reasons.append(
                "insufficient_valid_draws"
                if valid < required
                else "insufficient_order_statistic_resolution"
            )
        ci = None
        p = None
        if bounds is not None and not reasons:
            if grouped:
                obs = result.lift / stat.se
                ci = _interval(
                    (result.lift - bounds[1] * stat.se, result.lift - bounds[0] * stat.se),
                    level,
                    "studentized_cluster_bootstrap_t",
                    valid,
                )
                p = (1 + int(np.count_nonzero(draws >= obs)) + stat.tail_correction) / (1 + valid)
            else:
                ci = _interval(bounds, level, "joint_row_bootstrap", valid)
                if binary and not weighted:
                    other = total_success - stat.success
                    p = float(
                        fisher_exact(
                            [
                                [stat.success, result.support - stat.success],
                                [other, result.complement - other],
                            ],
                            alternative="greater",
                        ).pvalue
                    )
                else:
                    p = (1 + int(np.count_nonzero(draws <= 0))) / (1 + valid)
        evidences[stat.i] = replace(
            result,
            valid_draws=valid,
            rate_interval=rate,
            lift_interval=ci,
            p_value=p,
            reasons=tuple(reasons),
        )


def verify_family(
    badness: ArrayLike,
    memberships: Sequence[ArrayLike],
    *,
    binary: bool,
    groups: ArrayLike | None = None,
    sample_weights: ArrayLike | None = None,
    config: EvalConfig,
) -> list[Evidence]:
    a = np.asarray(badness, dtype=np.float64)
    if a.ndim != 1 or not np.all(np.isfinite(a)) or (binary and np.any((a != 0) & (a != 1))):
        raise ValueError("expected finite eligible badness matching the declared lens")
    if any(np.shape(mask) != a.shape for mask in memberships):
        raise ValueError("verification memberships must align with badness")
    w = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    weighted = w is not None
    if w is not None and (w.shape != a.shape or np.any(w < 0) or float(np.sum(w)) <= 0.0):
        raise ValueError("sample_weights must align with badness and have positive total")
    n = len(a)
    family = len(memberships)
    if not family:
        return []
    grouped = groups is not None
    ids = None
    if grouped:
        if np.shape(groups) != a.shape:
            raise ValueError("group IDs must align with eligible rows")
        ids = np.unique(groups, return_inverse=True)[1]
    reps, freqs = (
        _compressed_rows(a, memberships)
        if binary and not grouped and not weighted
        else (None, None)
    )
    # Center once before reductions: a common additive shift to all losses
    # cannot alter a lift or its studentized inference.
    origin = float(a[0]) if n else 0.0
    centered = a - origin
    w_total = float(np.sum(w)) if w is not None else float(n)
    base = (
        (float(np.sum(w * centered) / w_total) if w is not None else float(np.mean(centered)))
        if n
        else 0.0
    )
    span = float(np.ptp(a)) if n else 0.0
    if w is not None:
        ng = np.bincount(ids, weights=w) if ids is not None else w
        bg = (
            np.bincount(ids, weights=w * (centered - base))
            if ids is not None
            else w * (centered - base)
        )
    else:
        ng = (
            np.bincount(ids).astype(np.float64)
            if ids is not None
            else np.ones(n if reps is None else reps.size)
        )
        bg = (
            np.bincount(ids, weights=centered - base)
            if ids is not None
            else (centered - base if reps is None else centered[reps] - base)
        )
    units = len(ng)
    method = (
        "studentized_cluster_bootstrap_t"
        if grouped
        else ("fisher_exact" if (binary and not weighted) else "joint_row_bootstrap")
    )
    results: list[Evidence] = []
    total_success = int(np.sum(a)) if (binary and not weighted) else 0
    tile = max(1, min(family, 12_000_000 // max(1, units * (14 if grouped else 4))))
    for start in range(0, family, tile):
        stats = []
        for i in range(start, min(family, start + tile)):
            mask = np.asarray(memberships[i], dtype=np.bool_)
            support = int(np.count_nonzero(mask))
            comp = n - support
            if w is not None:
                ws = float(np.sum(w[mask]))
                wc = w_total - ws
                s = float(np.sum(w[mask] * centered[mask]) / ws) if ws > 0.0 else None
                ns = (
                    np.bincount(ids[mask], weights=w[mask], minlength=units)
                    if ids is not None
                    else np.where(mask, w, 0.0)
                )
            else:
                ws = float(support)
                wc = float(comp)
                s = float(np.mean(centered[mask])) if support else None
                ns = (
                    np.bincount(ids[mask], minlength=units).astype(np.float64)
                    if ids is not None
                    else (mask if reps is None else mask[reps]).astype(np.float64)
                )
            lift = s - base if s is not None else None
            if grouped and lift is not None and abs(lift) <= 32 * _EPS * span:
                lift = 0.0
            success = int(np.sum(a[mask])) if (binary and not weighted) else 0
            rate = (
                _interval(
                    wilson(success, support, config.interval_level),
                    config.interval_level,
                    "wilson_descriptive",
                )
                if (binary and not weighted)
                else None
            )
            eff_s = _kish(ns) if grouped else None
            eff_c = _kish(ng - ns) if grouped else None
            reasons = []
            if support < config.min_slice_support or (w is not None and ws <= 0.0):
                reasons.append("insufficient_verification_support")
            if not comp or (w is not None and wc <= 0.0):
                reasons.append("empty_complement")
            if eff_s is not None and eff_c is not None:
                eff = min(eff_s, eff_c)
                if eff < config.min_verification_groups or (2.0 ** (-eff)) * family >= 0.05:
                    reasons.append("insufficient_cluster_support")
            if (
                s is not None
                and ws > 0.0
                and (not reasons or ((not binary or weighted) and units >= 2))
            ):
                if w is not None:
                    ag = (
                        np.bincount(
                            ids[mask], weights=w[mask] * (centered[mask] - s), minlength=units
                        )
                        if ids is not None
                        else ns * (centered - s)
                    )
                else:
                    ag = (
                        np.bincount(ids[mask], weights=centered[mask] - s, minlength=units)
                        if ids is not None
                        else ns * ((centered if reps is None else centered[reps]) - s)
                    )
                x = np.column_stack((ns / ws, ag / ws, ng / w_total, bg / w_total))
                se = 0.0
                if grouped:
                    psi = x[:, 1] - x[:, 3]
                    se = float(np.linalg.norm(psi) * sqrt(units / (units - 1)))
                    if se <= 64 * _EPS * span * (np.linalg.norm(x[:, 0]) + np.linalg.norm(x[:, 2])):
                        reasons.append("zero_standard_error")
                stats.append(
                    _DrawStat(
                        i,
                        x,
                        se,
                        success,
                        np.empty(config.inference_rounds),
                        np.empty(config.inference_rounds),
                    )
                )
            results.append(
                Evidence(
                    support,
                    comp,
                    origin + base if n else None,
                    origin + s if s is not None else None,
                    lift,
                    rate,
                    None,
                    None,
                    1.0,
                    0,
                    eff_s,
                    eff_c,
                    tuple(reasons),
                    False,
                    method,
                    weighted_support=ws if weighted else None,
                    weighted_complement=wc if weighted else None,
                )
            )
        _process_tile(
            stats,
            results,
            grouped,
            binary,
            weighted,
            config,
            freqs,
            span,
            total_success,
            a,
            ids,
            memberships,
        )
    q = bh_adjust([1.0 if e.p_value is None else e.p_value for e in results])
    for i, e in enumerate(results):
        reasons = list(e.reasons)
        if not reasons:
            if e.lift_interval is None or e.lift_interval.lower <= 0:
                reasons.append("lift_interval_not_positive")
            if q[i] >= config.fdr:
                reasons.append("failed_fdr")
        results[i] = replace(e, q_value=float(q[i]), verified=not reasons, reasons=tuple(reasons))
    return results
