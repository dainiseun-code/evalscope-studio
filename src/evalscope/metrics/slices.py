"""Compose a Discovery-only search and a frozen Verification family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ..config import SliceLens
from ..models import Interval, MetricEstimate, SliceResult, SliceRun
from ..predicates import predicate_expr
from .classification import HARD_REASON, LOG_EPSILON
from .slice_discovery import Candidate, Partition, discover, partition
from .slice_inference import Evidence, verify_family

if TYPE_CHECKING:
    from ..evaluation import AnalysisContext

_ALL_ROWS_LENSES = frozenset(("overall_error", "brier", "log_loss", "model_b_regression"))
_LOSS_LENSES = frozenset(("brier", "log_loss"))


@dataclass(frozen=True)
class _Lens:
    model: str
    lens: SliceLens
    pair: tuple[str, str] | None
    eligible: NDArray[np.bool_]
    badness: NDArray[np.float64] | None
    reason: str | None = None


def _lens_population(
    context: AnalysisContext,
    model: str | None,
    lens: SliceLens | None,
    pair: tuple[str, str] | None,
) -> _Lens:
    selected = model if model is not None else context.config.active_model
    if selected is None:
        selected = next(iter(context.points))
    if selected not in context.points:
        raise ValueError(f"Unknown model for slice discovery: {selected!r}")
    lens = lens if lens is not None else context.config.slice_lens
    y = context.dataset.y
    if lens in _ALL_ROWS_LENSES:
        eligible = np.ones(len(y), dtype=np.bool_)
    elif lens == "fnr":
        eligible = y
    elif lens == "fpr":
        eligible = ~y
    else:
        raise ValueError(f"Unknown slice lens: {lens!r}")

    if lens == "model_b_regression":
        pair = pair if pair is not None else context.config.default_pair
        if pair is None:
            return _Lens(
                selected,
                lens,
                None,
                eligible,
                None,
                "Model B regression requires two models in an ordered pair.",
            )
        a, b = pair
        if a == b or a not in context.points or b not in context.points:
            raise ValueError("Model B regression requires two distinct declared models")
        only_a_right = (context.masks[a] == y) & (context.masks[b] != y)
        return _Lens(b, lens, pair, eligible, only_a_right.astype(np.float64))

    if lens in _LOSS_LENSES:
        if context.points[selected].method == "hard_label":
            return _Lens(selected, lens, None, eligible, None, HARD_REASON)
        scores = context.dataset.scores[selected]
        if lens == "brier":
            badness = (scores - y) ** 2
        else:
            clipped = np.clip(scores, LOG_EPSILON, 1 - LOG_EPSILON)
            badness = -np.where(y, np.log(clipped), np.log1p(-clipped))
        return _Lens(selected, lens, None, eligible, badness)

    errors = context.masks[selected] != y
    return _Lens(selected, lens, None, eligible, errors.astype(np.float64))


def _estimate(
    metric_id: str,
    value: float | None,
    *,
    support: int,
    denominator: int | None,
    binary: bool,
    interval: Interval | None = None,
) -> MetricEstimate | None:
    if value is None:
        return None
    return MetricEstimate(
        metric_id=metric_id,
        value=value,
        unit="fraction" if binary else "unitless",
        direction="lower",
        support=support,
        denominator=denominator,
        interval=interval,
    )


def _result(
    candidate: Candidate,
    evidence: Evidence,
    *,
    question: _Lens,
    assignment: Partition,
    seed: int,
    family_size: int,
    verification_n: int,
    holdout_reasons: tuple[str, ...],
    calibration_bias: float | None,
) -> SliceResult:
    lens = question.lens
    binary = lens not in _LOSS_LENSES
    support = evidence.support
    baseline = _estimate(
        lens,
        evidence.baseline,
        support=verification_n,
        denominator=verification_n,
        binary=binary,
    )
    mean = _estimate(
        lens,
        evidence.mean,
        support=support,
        denominator=support,
        binary=binary,
        interval=evidence.rate_interval,
    )
    lift = _estimate(
        f"{lens}_lift",
        evidence.lift,
        support=support,
        denominator=None,
        binary=binary,
        interval=evidence.lift_interval,
    )
    verified = evidence.verified and not holdout_reasons
    return SliceResult(
        model=question.model,
        lens=lens,
        partition_seed=seed,
        partition_id=assignment.identity,
        predicate=candidate.predicate,
        label=candidate.label,
        sources=tuple(candidate.sources),
        discovery_support=candidate.support,
        discovery_mean=candidate.mean,
        discovery_lift=candidate.lift,
        verification_support=support,
        verification_fraction=support / verification_n if verification_n else None,
        complement_support=evidence.complement,
        baseline=baseline,
        slice_estimate=mean,
        lift=lift,
        p_value=evidence.p_value,
        q_value=evidence.q_value,
        family_size=family_size,
        status="verified" if verified else "exploratory",
        reasons=tuple(dict.fromkeys((*holdout_reasons, *evidence.reasons))),
        effective_slice_groups=evidence.effective_slice_groups,
        effective_complement_groups=evidence.effective_complement_groups,
        valid_draws=evidence.valid_draws,
        method=evidence.method,
        calibration_bias=calibration_bias if verified else None,
    )


def run_slices(
    context: AnalysisContext,
    *,
    model: str | None = None,
    lens: SliceLens | None = None,
    pair: tuple[str, str] | None = None,
    assignment: Partition | None = None,
    retuned: bool = False,
) -> SliceRun:
    """Discover and verify one declared lens at the existing operating point(s)."""
    dataset, settings = context.dataset, context.config
    question = _lens_population(context, model, lens, pair)
    y, groups = dataset.y, dataset.groups
    assignment = partition(y, groups, settings.seed) if assignment is None else assignment
    d, v = assignment.discovery, assignment.verification
    if d.shape != y.shape or v.shape != y.shape or d.dtype != np.bool_ or v.dtype != np.bool_:
        raise ValueError("slice partition must contain two aligned Boolean masks")
    if np.any(d & v) or (assignment.reason is None and not np.all(d | v)):
        raise ValueError("slice partition must assign each row to exactly one half")

    dn, vn = int(np.count_nonzero(d)), int(np.count_nonzero(v))
    de, ve = d & question.eligible, v & question.eligible
    den, ven = int(np.count_nonzero(de)), int(np.count_nonzero(ve))
    dp = float(np.mean(y[d])) if dn else None
    vp = float(np.mean(y[v])) if vn else None
    dg = vg = None
    if groups is not None:
        dgroups, vgroups = np.unique(groups[d]), np.unique(groups[v])
        if np.intersect1d(dgroups, vgroups, assume_unique=True).size:
            raise ValueError("slice partition may not split an entity across halves")
        dg, vg = int(dgroups.size), int(vgroups.size)
    operating_points = {name: context.points[name] for name in (question.pair or (question.model,))}

    notes = []
    if dn and vn and abs(dn - vn) / (dn + vn) > 0.10:
        notes.append("Discovery and Verification have unequal row counts.")
    if dp is not None and vp is not None and abs(dp - vp) > 0.10:
        notes.append("Positive prevalence differs between Discovery and Verification.")
    holdout_reasons = []
    if any(point.provenance == "full_data_solved" for point in operating_points.values()):
        holdout_reasons.append("full_data_tuned_point")
        notes.append(
            "An operating point was tuned on the full evaluation table, including Verification. "
            "This run is exploratory; a fixed or Discovery-only point is needed to verify."
        )
    if retuned:
        holdout_reasons.append("retuned_after_verification")
        notes.append(
            "Settings were retuned after viewing Verification. FDR does not account for repeated "
            "human searches; this run is exploratory."
        )

    results: tuple[SliceResult, ...] = ()
    reason = question.reason or assignment.reason
    badness = question.badness
    lens_rows = {"fnr": "truth-positive", "fpr": "truth-negative"}.get(question.lens, "eligible")
    if reason is None and not dn * vn:
        reason = "Discovery and Verification must both be nonempty."
    if reason is None and den < settings.min_slice_support:
        reason = (
            f"Discovery has {den} {lens_rows} rows; "
            f"at least {settings.min_slice_support} are required."
        )
    if reason is None and not dataset.features:
        reason = "No eligible feature columns are available for Discovery."
    if reason is None and badness is not None:
        if ven == 0:
            reason = f"Verification has no {lens_rows} rows for this lens."
            holdout_reasons.append("no_eligible_verification_rows")
        elif ven <= settings.min_slice_support:
            holdout_reasons.append("insufficient_eligible_verification_support")
            notes.append(
                f"Verification has {ven} {lens_rows} rows; a slice needs at least "
                f"{settings.min_slice_support} members and a nonempty complement."
            )
        frame = dataset.frame
        candidates, discovery_notes = discover(
            frame, dataset.features, badness, de, full_discovery_n=dn, config=settings
        )
        notes.extend(discovery_notes)
        if not candidates:
            reason = reason or "No Discovery candidates met the support and positive-lift rules."
        else:
            if ven:
                verification = frame.filter(pl.Series(ve))
                membership = verification.select(
                    predicate_expr(candidate.predicate).fill_null(False).alias(f"_rule_{index}")
                    for index, candidate in enumerate(candidates)
                )
                masks = [np.asarray(column.to_numpy(), dtype=np.bool_) for column in membership]
            else:
                masks = [np.empty(0, dtype=np.bool_)] * len(candidates)
            evidence = verify_family(
                badness[ve],
                masks,
                binary=question.lens not in _LOSS_LENSES,
                groups=groups[ve] if groups is not None else None,
                config=settings,
            )
            biases: list[float | None] = [None] * len(candidates)
            if not holdout_reasons and context.points[question.model].method != "hard_label":
                bias = dataset.scores[question.model][ve] - y[ve]
                biases = [
                    float(np.mean(bias[mask])) if ev.verified else None
                    for mask, ev in zip(masks, evidence, strict=True)
                ]
            results = tuple(
                _result(
                    candidate,
                    ev,
                    question=question,
                    assignment=assignment,
                    seed=settings.seed,
                    family_size=len(candidates),
                    verification_n=ven,
                    holdout_reasons=tuple(holdout_reasons),
                    calibration_bias=bias,
                )
                for candidate, ev, bias in zip(candidates, evidence, biases, strict=True)
            )

    return SliceRun(
        model=question.model,
        lens=question.lens,
        pair=question.pair,
        partition_id=assignment.identity,
        seed=settings.seed,
        discovery_rows=dn,
        verification_rows=vn,
        discovery_groups=dg,
        verification_groups=vg,
        discovery_prevalence=dp,
        verification_prevalence=vp,
        discovery_eligible=den,
        verification_eligible=ven,
        family_size=len(results),
        results=results,
        notes=tuple(notes),
        reason=reason,
        operating_points=operating_points,
        settings=settings,
    )
