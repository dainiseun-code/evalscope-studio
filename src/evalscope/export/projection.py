"""Bounded public projection. Inference is copied, never refitted or resampled."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import JsonValue

from ..config import SliceLens
from ..evaluation import AnalysisContext
from ..metrics.comparison import _score_bins
from ..metrics.slice_discovery import partition
from ..models import (
    CapturedCohort,
    ConfusionFilter,
    DecisionFilter,
    DisagreementFilter,
    EvaluationReport,
    FeatureFilter,
    Label,
    MulticlassConfusionFilter,
    PredicateCondition,
    PredicateNode,
    RedactedFilter,
    RowFilter,
    SamplePrivacy,
    SliceFilter,
    SliceResult,
    SnapshotState,
)
from ..predicates import predicate_expr
from ..server.explorer import Distribution, _distributions, _json, _select, _sort_model

Mask = NDArray[np.bool_]
Indices = NDArray[np.int64]
Cell = Literal["TP", "FP", "FN", "TN"]
Quadrant = Literal["both_right", "only_a_right", "only_b_right", "both_wrong"]


def _quadrants(a: Mask, b: Mask) -> Iterator[tuple[Quadrant, Mask]]:
    yield "only_a_right", a & ~b
    yield "only_b_right", ~a & b
    yield "both_wrong", ~a & ~b
    yield "both_right", a & b


def _top(mask: Mask, conf: NDArray[np.float64] | None, cap: int) -> Iterator[int]:
    idx = np.flatnonzero(mask)
    if conf is None or not len(idx):
        return map(int, idx[:cap])
    values = conf[idx]
    if len(idx) > cap:
        # Resolve ties *before* truncating, on stable original ordinal.
        cut = np.partition(values, -cap)[-cap]
        better = idx[values > cut]
        idx = np.concatenate((better, idx[values == cut][: cap - len(better)]))
    return map(int, idx[np.lexsort((idx, -conf[idx]))])


def _pool(
    context: AnalysisContext,
    report: EvaluationReport,
    current: Indices,
    filtered: bool,
    cap: int,
) -> Indices:
    task = context.dataset.metadata.task
    y = context.dataset.y
    n_total = len(context.dataset.target_values)
    k = min(cap, n_total)
    if not k:
        return np.empty(0, dtype=np.int64)
    chosen: dict[int, None] = {}
    if filtered:
        chosen.update(dict.fromkeys(map(int, current[: (k + 1) // 2])))
    if k < n_total and len(chosen) < k:
        buckets: deque[Iterator[int]] = deque()
        if task == "regression":
            y_val = context.dataset.target_values
            all_mask = np.ones(n_total, dtype=np.bool_)
            for name in context.points:
                abs_err = np.abs(context.dataset.scores[name] - y_val)
                buckets.append(_top(all_mask, abs_err, k))
        elif task == "multiclass":
            y_int = context.dataset.y_int
            assert y_int is not None
            k_classes = len(context.dataset.metadata.class_labels)
            row_idx = np.arange(n_total)
            confidence_mc: dict[str, NDArray[np.float64] | None] = {}
            correct_mc: dict[str, Mask] = {}
            for name in context.points:
                pred_int = context.dataset.pred_int[name]
                probs = context.dataset.probs.get(name)
                confidence_mc[name] = None if probs is None else (1.0 - probs[row_idx, y_int])
                correct_mc[name] = pred_int == y_int
                buckets.append(_top(~correct_mc[name], confidence_mc[name], k))
            for pair in report.comparisons:
                a, b = pair.model_a, pair.model_b
                for quadrant, mask in _quadrants(correct_mc[a], correct_mc[b]):
                    conf = None
                    if quadrant == "only_a_right":
                        conf = confidence_mc[b]
                    elif quadrant == "only_b_right":
                        conf = confidence_mc[a]
                    elif quadrant == "both_wrong":
                        ca, cb = confidence_mc[a], confidence_mc[b]
                        conf = cb if ca is None else ca if cb is None else np.maximum(ca, cb)
                    buckets.append(_top(mask, conf, k))
            for name in context.points:
                pred_int = context.dataset.pred_int[name]
                for i in range(k_classes):
                    for j in range(k_classes):
                        buckets.append(_top((y_int == i) & (pred_int == j), confidence_mc[name], k))
        else:
            confidence: dict[str, NDArray[np.float64] | None] = {}
            correct = {}
            for name, pred in context.masks.items():
                scores = context.dataset.scores[name]
                confidence[name] = (
                    None
                    if context.points[name].method == "hard_label"
                    else np.where(y, 1 - scores, scores)
                )
                correct[name] = pred == y
                buckets.append(_top(~correct[name], confidence[name], k))
            for pair in report.comparisons:
                a, b = pair.model_a, pair.model_b
                for quadrant, mask in _quadrants(correct[a], correct[b]):
                    conf = None
                    if quadrant == "only_a_right":
                        conf = confidence[b]
                    elif quadrant == "only_b_right":
                        conf = confidence[a]
                    elif quadrant == "both_wrong":
                        ca, cb = confidence[a], confidence[b]
                        conf = cb if ca is None else ca if cb is None else np.maximum(ca, cb)
                    buckets.append(_top(mask, conf, k))
            for name, pred in context.masks.items():
                for errors in (y & ~pred, ~y & pred):
                    buckets.append(_top(errors, confidence[name], k))
        while buckets and len(chosen) < k:
            bucket = buckets.popleft()
            for ordinal in bucket:
                if ordinal not in chosen:
                    chosen[ordinal] = None
                    buckets.append(bucket)
                    break
    for fallback in (current, context.dataset.ordinals):
        if len(chosen) < k:
            for index in fallback:
                chosen[int(index)] = None
                if len(chosen) == k:
                    break
    return np.fromiter(chosen, dtype=np.int64, count=len(chosen))


def _conditions(node: PredicateNode) -> Iterator[PredicateCondition]:
    if isinstance(node, PredicateCondition):
        yield node
    else:
        for child in node.children:
            yield from _conditions(child)


def _review(rules: set[PredicateNode], context: AnalysisContext) -> set[PredicateNode]:
    """Review each literal (including the *excluded* levels of OTHER) once.

    Keep supported aggregate category labels, not rare levels, free-form IDs,
    full-population constants or values duplicated from an ID/group role.
    """
    ds = context.dataset
    frame = ds.frame
    conditions = {c for node in rules for c in _conditions(node)}
    strings = sorted({v for c in conditions for v in (c.value, *c.values) if isinstance(v, str)})
    identifiers: set[str] = set()
    if strings:
        for name in (ds.metadata.id_col, ds.metadata.group_col):
            if name:
                col = frame[name].cast(pl.String)
                identifiers.update(col.filter(col.is_in(strings)).unique().to_list())
    admitted: set[PredicateCondition] = set()
    by_column: dict[str, list[PredicateCondition]] = defaultdict(list)
    for c in conditions:
        by_column[c.column].append(c)
    for name, group in by_column.items():
        if name not in ds.features:
            continue
        s = frame[name]
        identity_name = re.search(
            r"(?:^|[_\W])(id|key|uuid|identifier|email|phone|name|address)(?:$|[_\W])", name.lower()
        )
        nearly_unique = s.dtype.is_integer() and s.n_unique() >= max(10, 0.9 * len(s))
        counts: dict[object, int] | None = None
        for c in group:
            if c.operator in ("is_null", "is_not_null"):
                admitted.add(c)
                continue
            if identity_name or nearly_unique:
                continue
            values = [v for v in (c.value, *c.values) if v is not None]
            if any(
                isinstance(v, str)
                and (
                    v in identifiers or len(v) > 48 or re.search(r"@|://|\d{5}|[0-9a-fA-F]{12}", v)
                )
                for v in values
            ):
                continue
            if c.operator not in ("f32_le", "f32_gt", "lt", "le", "gt", "ge"):
                if counts is None:
                    freq = s.rename("level").value_counts(name="n")
                    counts = dict(freq.iter_rows()) if freq.height <= 64 else {}
                if any(not 5 <= counts.get(v, 0) <= len(s) - 5 for v in values):
                    continue
            admitted.add(c)
    return {node for node in rules if all(c in admitted for c in _conditions(node))}


def _redact_result(result: SliceResult, approved: set[PredicateNode]) -> SliceResult:
    if result.predicate in approved:
        return result
    return result.model_copy(
        update={"label": "Rule redacted", "predicate": None, "predicate_redacted": True}
    )


def _dist(
    items: Sequence[Distribution], *, redacted: bool, overall: bool
) -> tuple[dict[str, JsonValue], ...]:
    output: list[dict[str, JsonValue]] = []
    for item in items:
        if redacted:
            # Raw categorical labels and even numeric extrema may be identifiers.
            # Keep aggregate support/missingness without echoing any raw value.
            bins: list[JsonValue] = []
            for kind in ("present", "missing"):
                included = [b for b in item.bins if (b.bucket == "missing") == (kind == "missing")]
                bins.append(
                    {
                        "label": kind.title(),
                        "bucket": kind,
                        "overall": sum(b.overall for b in included),
                        "selected": sum(b.overall if overall else b.selected for b in included),
                    }
                )
            output.append({"column": item.column, "kind": "presence", "bins": bins})
        else:
            bins = []
            for b in item.bins:
                entry = b.model_dump(mode="json")
                if overall:
                    entry["selected"] = b.overall
                bins.append(entry)
            output.append({"column": item.column, "kind": item.kind, "bins": bins})
    return tuple(output)


def project(
    report: EvaluationReport,
    context: AnalysisContext,
    *,
    filters: Sequence[RowFilter] = (),
    state: SnapshotState | None = None,
) -> EvaluationReport:
    """Capture exact cohort totals with indices only into one deduplicated sample pool."""
    if report.operating_points != context.points or report.metadata != context.dataset.metadata:
        raise ValueError("Projection requires the report's original dataset and operating points")
    state = (
        state
        or report.captured_state
        or SnapshotState(
            active_model=context.config.active_model,
            pair=context.config.default_pair,
            lens=context.config.slice_lens,
            operating_points=context.points,
            calibration_bins=context.config.calibration_bins,
        )
    )
    chips = tuple(filters)
    if not chips and state.filters:
        if any(isinstance(f, RedactedFilter) for f in state.filters):
            raise ValueError("Original live filters are required to project a redacted cohort")
        chips = tuple(f for f in state.filters if not isinstance(f, RedactedFilter))
    if not chips and state.filter is not None:
        chips = (FeatureFilter(predicate=state.filter),)
    cap = min(
        report.config.effective_sample_cap,
        context.config.effective_sample_cap,
        report.privacy.sample_cap,
    )
    if report.privacy.redacted:
        cap = 0
    hidden = cap == 0
    rules: dict[PredicateNode, list[SliceResult]] = defaultdict(list)
    for result in (*report.slices, *(r for run in report.slice_runs for r in run.results)):
        if result.predicate is not None:
            rules[result.predicate].append(result)
    approved = _review(set(rules), context) if hidden else set(rules)
    selection = _select(
        context, chips, state.active_model, state.pair, state.sort_by, state.descending
    )
    chips = selection.filters
    total = len(selection.indices)
    public_chips: tuple[RowFilter | RedactedFilter, ...] = tuple(
        RedactedFilter()
        if hidden
        and not isinstance(
            f, (ConfusionFilter, MulticlassConfusionFilter, DisagreementFilter, DecisionFilter)
        )
        and not (isinstance(f, SliceFilter) and f.predicate in approved)
        else f
        for f in chips
    )
    state = state.model_copy(
        update={
            "filters": public_chips,
            "filter": None if hidden else state.filter,
            "matched": total,
            "operating_points": context.points,
        }
    )

    ds = context.dataset
    pool = _pool(context, report, selection.indices, bool(chips), cap)
    # Only gather the bounded pool. Never convert the full aligned table to Python objects.
    rows = tuple(
        {k: _json(v) for k, v in row.items()} for row in selection.rows(pool).iter_rows(named=True)
    )
    summaries = _distributions(selection.frame, ds.features, selection.selected)
    # Current membership is ordered exactly like Live, including the explicit sort.
    lookup = np.full(len(ds.y), -1, dtype=np.int64)
    lookup[pool] = np.arange(len(pool))
    current_indices = lookup[selection.indices]
    cohorts = [
        CapturedCohort(
            filters=public_chips,
            total=total,
            sample_indices=tuple(map(int, current_indices[current_indices >= 0])),
            distributions=_dist(summaries, redacted=hidden, overall=False),
            polars_code=None if hidden else selection.polars_code,
            pandas_code=None if hidden else selection.pandas_code,
        )
    ]
    seen = {chips}

    def add(
        chip: tuple[RowFilter, ...],
        count: int,
        members: Mask,
        dist: tuple[dict[str, JsonValue], ...] = (),
    ) -> None:
        if chip not in seen:
            seen.add(chip)
            positions = np.flatnonzero(members)
            if positions.size > 1:
                # For secondary cohorts sort only bounded pool members, not N rows
                # per chip. The default Explorer order is errors by confidence,
                # then base ordinal; hard models retain base order.
                name = _sort_model(context, chip, None, state.pair)
                ordinals = pool[positions]
                if context.points[name].method == "continuous":
                    err = np.abs(ds.scores[name][ordinals] - ds.target_values[ordinals])
                    order = np.lexsort((ordinals, -err))
                elif context.points[name].method == "hard_label":
                    order = np.argsort(ordinals)
                elif context.points[name].method == "multiclass_argmax":
                    assert ds.y_int is not None
                    y_o = ds.y_int[ordinals]
                    wrong = ds.pred_int[name][ordinals] != y_o
                    p_true = ds.probs[name][ordinals, y_o]
                    confidence = np.where(wrong, 1.0 - p_true, -1.0)
                    order = np.lexsort((ordinals, -confidence))
                elif context.points[name].method == "multiclass_hard":
                    assert ds.y_int is not None
                    wrong = (ds.pred_int[name][ordinals] != ds.y_int[ordinals]).astype(np.int64)
                    order = np.lexsort((ordinals, -wrong))
                else:
                    truth = ds.y[ordinals]
                    wrong = context.masks[name][ordinals] != truth
                    p = ds.scores[name][ordinals]
                    confidence = np.where(wrong, np.where(truth, 1 - p, p), -1.0)
                    order = np.lexsort((ordinals, -confidence))
                positions = positions[order]
            cohorts.append(
                CapturedCohort(
                    filters=chip,
                    total=count,
                    sample_indices=tuple(map(int, positions)),
                    distributions=dist,
                )
            )

    if chips:
        add(
            (),
            len(ds.y),
            np.ones(len(pool), dtype=bool),
            _dist(summaries, redacted=hidden, overall=True),
        )

    y = ds.y[pool]
    correct: dict[str, Mask] = {}
    if ds.metadata.task == "binary":
        for name, scores_mask in context.masks.items():
            pred = scores_mask[pool]
            correct[name] = pred == y
            alert_count = int(np.count_nonzero(scores_mask))
            add((DecisionFilter(model=name, positive=True),), alert_count, pred)
            add((DecisionFilter(model=name, positive=False),), len(ds.y) - alert_count, ~pred)
            cells: dict[Cell, Mask] = {
                "TP": y & pred,
                "FP": ~y & pred,
                "FN": y & ~pred,
                "TN": ~y & ~pred,
            }
            for cell, members in cells.items():
                add(
                    (ConfusionFilter(model=name, cell=cell),),
                    report.confusions[name][cell],
                    members,
                )
    elif ds.metadata.task == "multiclass":
        assert ds.y_int is not None
        y_pool_int = ds.y_int[pool]
        class_labels = ds.metadata.class_labels
        for name in context.points:
            pred_pool_int = ds.pred_int[name][pool]
            correct[name] = pred_pool_int == y_pool_int
            mc = report.multiclass_confusions[name]
            for i, true_lbl in enumerate(class_labels):
                for j, pred_lbl in enumerate(class_labels):
                    add(
                        (
                            MulticlassConfusionFilter(
                                model=name, true_class=true_lbl, predicted_class=pred_lbl
                            ),
                        ),
                        mc.counts[i][j],
                        (y_pool_int == i) & (pred_pool_int == j),
                    )
    if ds.metadata.task in ("binary", "multiclass"):
        for pair in report.comparisons:
            a, b = pair.model_a, pair.model_b
            if pair.quadrants is not None:
                for q, members in _quadrants(correct[a], correct[b]):
                    n = pair.quadrants[q]
                    add((DisagreementFilter(a=a, b=b, quadrant=q),), n, members)
                    reverse: Quadrant = (
                        "only_b_right"
                        if q == "only_a_right"
                        else "only_a_right"
                        if q == "only_b_right"
                        else q
                    )
                    add((DisagreementFilter(a=b, b=a, quadrant=reverse),), n, members)

    verifications: dict[int, Mask] = {}
    run_target_classes: dict[tuple[PredicateNode, SliceLens, int], Label | None] = {
        (res.predicate, res.lens, res.partition_seed): run.target_class
        for run in report.slice_runs
        for res in run.results
        if res.predicate is not None
    }
    # Evaluate each frozen rule once for both eligible populations (all / verification).
    # Seeded holdout assignment is shared across models, lenses and candidates.
    for node, results in rules.items():
        if node not in approved:
            continue
        mask = selection.frame.select(predicate_expr(node).fill_null(False)).to_series().to_numpy()
        all_count = int(mask.sum())
        positives = int(np.count_nonzero(mask & ds.y))
        all_members = mask[pool]
        for result in results:
            t_cls = run_target_classes.get((node, result.lens, result.partition_seed))
            common = SliceFilter(
                predicate=node,
                population="all",
                lens=result.lens,
                seed=result.partition_seed,
                target_class=t_cls,
            )
            verify = common.model_copy(update={"population": "verification"})
            if (common,) in seen and (verify,) in seen:
                continue
            count, members = all_count, all_members
            if result.lens == "fnr":
                count, members = positives, all_members & y
            elif result.lens == "fpr":
                count, members = all_count - positives, all_members & ~y
            elif result.lens == "class_error" and ds.y_int is not None and t_cls is not None:
                cls_idx = ds.metadata.class_labels.index(t_cls)
                cls_mask = ds.y_int == cls_idx
                count = int(np.count_nonzero(mask & cls_mask))
                members = all_members & cls_mask[pool]
            add((common,), count, members)
            if result.partition_seed not in verifications and pool.size:
                target = (
                    ds.target_values
                    if ds.metadata.task == "regression"
                    else ds.y_int
                    if ds.metadata.task == "multiclass"
                    else ds.y
                )
                assert target is not None
                verifications[result.partition_seed] = partition(
                    target, ds.groups, result.partition_seed, task=ds.metadata.task
                ).verification[pool]
            eligible = verifications.get(result.partition_seed, members)
            add((verify,), result.verification_support, members & eligible)

    pairs = []
    for pair in report.comparisons:
        if hidden and pair.scatter:
            if ds.metadata.task == "multiclass":
                assert ds.y_int is not None
                r_ix = np.arange(ds.y_int.size)
                a_sc = ds.probs[pair.model_a][r_ix, ds.y_int]
                b_sc = ds.probs[pair.model_b][r_ix, ds.y_int]
                bins = _score_bins(a_sc, b_sc)
            else:
                a_sc, b_sc = ds.scores[pair.model_a], ds.scores[pair.model_b]
                if ds.metadata.task == "regression":
                    lo = float(min(np.min(a_sc), np.min(b_sc)))
                    hi = float(max(np.max(a_sc), np.max(b_sc)))
                    bins = _score_bins(a_sc, b_sc, bounds=(lo, hi))
                else:
                    bins = _score_bins(a_sc, b_sc)
            pair = pair.model_copy(update={"scatter": (), "score_bins": bins})
        pairs.append(pair)
    parities = (
        {name: p.model_copy(update={"points": ()}) for name, p in report.parity.items()}
        if hidden
        else report.parity
    )
    projected = report.model_copy(
        update={
            "captured_state": state,
            "cohorts": tuple(cohorts),
            "comparisons": tuple(pairs),
            "parity": parities,
            "sample_rows": rows,
            "privacy": SamplePrivacy(population_total=len(ds.y), sample_cap=cap, redacted=hidden),
            "slices": tuple(_redact_result(s, approved) for s in report.slices)
            if hidden
            else report.slices,
            "slice_runs": tuple(
                run.model_copy(
                    update={"results": tuple(_redact_result(s, approved) for s in run.results)}
                )
                for run in report.slice_runs
            )
            if hidden
            else report.slice_runs,
        }
    )
    projected._context = None
    projected._correctness = {}
    return projected
