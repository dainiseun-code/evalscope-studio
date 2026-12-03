"""Partition once, then learn and rank a fixed testing family on Discovery only."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import (
    GroupShuffleSplit,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
)
from sklearn.tree import DecisionTreeRegressor

from ..config import EvalConfig, TaskKind
from ..models import Label, PredicateAnd, PredicateCondition, PredicateNode
from ..predicates import predicate_expr, predicate_label


@dataclass(frozen=True)
class Partition:
    discovery: NDArray[np.bool_]
    verification: NDArray[np.bool_]
    identity: str
    reason: str | None


def partition(
    y: ArrayLike, groups: ArrayLike | None, seed: int, *, task: TaskKind = "binary"
) -> Partition:
    truth = np.asarray(y)
    if truth.ndim != 1:
        raise ValueError("expected 1D truth vector")
    if task == "binary" and not np.all((truth == 0) | (truth == 1)):
        raise ValueError("expected binary truth vector")
    n = len(truth)
    d, v = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    digest = hashlib.sha256(f"{task}-split-2:{seed}:{groups is not None}:".encode())
    digest.update(
        truth.astype("u1").tobytes()
        if task == "binary"
        else truth.astype("<i8").tobytes()
        if task == "multiclass"
        else truth.astype("<f8").tobytes()
    )
    codes = None
    if groups is not None:
        g = np.asarray(groups)
        if g.shape != truth.shape:
            raise ValueError("groups must align with truth")
        _, codes = np.unique(g, return_inverse=True)
        digest.update(codes.astype("<i8").tobytes())
    reason = None
    try:
        if task == "regression":
            if codes is None:
                splitter = ShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                di, vi = next(splitter.split(truth))
            else:
                if len(np.unique(codes)) < 2:
                    raise ValueError("at least two independent groups are required")
                gsplitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                di, vi = next(gsplitter.split(truth, truth, codes))
        elif codes is None:
            splitter_bin = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            di, vi = next(splitter_bin.split(truth, truth))
        else:
            if len(np.unique(codes)) < 2:
                raise ValueError("at least two independent groups are required")
            grouped = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
            di, vi = next(grouped.split(truth, truth, codes))
        if len(di) == 0 or len(vi) == 0:
            raise ValueError("empty partition")
        d[di], v[vi] = True, True
    except ValueError as exc:
        reason = (
            f"Holdout split unavailable: {exc}"
            if task == "regression"
            else f"Stratified holdout unavailable: {exc}"
        )
    digest.update(d.tobytes())
    d.setflags(write=False)
    v.setflags(write=False)
    return Partition(d, v, digest.hexdigest(), reason)


@dataclass(frozen=True)
class Candidate:
    predicate: PredicateNode
    label: str
    sources: tuple[str, ...]
    support: int
    mean: float
    lift: float
    weighted_support: float | None = None


@dataclass(frozen=True)
class _Dimension:
    """One numeric or indicator column in sklearn's Float32 design matrix."""

    column: str
    impute: float | None = None
    zero: PredicateCondition | None = None
    one: PredicateCondition | None = None

    def branch(self, threshold: float, *, left: bool) -> PredicateCondition:
        if self.impute is not None:
            return PredicateCondition(
                column=self.column,
                operator="f32_le" if left else "f32_gt",
                value=threshold,
                impute=self.impute,
            )
        condition = self.zero if left else self.one
        assert condition is not None
        return condition


def _category_intersection(group: Sequence[PredicateCondition]) -> list[PredicateCondition]:
    """Canonical intersection over non-null levels plus an independent null bit."""
    name = group[0].column
    allow: set[Label] | None = None  # None = all levels, including unseen.
    deny: set[Label] = set()
    null = True
    for c in group:
        if c.operator == "ne_missing":
            assert c.value is not None
            deny.add(c.value)
        elif c.operator == "is_null_or_in":
            allow = set(c.values) if allow is None else allow.intersection(c.values)
        elif c.operator == "not_in":
            deny.update(c.values)
            null = False
        else:
            assert c.operator == "is_not_null"
            null = False
    if allow is not None:
        retained = tuple(sorted(allow - deny))
        if not retained and null:
            return [PredicateCondition(column=name, operator="is_null")]
        if len(retained) == 1 and not null:
            return [PredicateCondition(column=name, operator="eq", value=retained[0])]
        return [
            PredicateCondition(
                column=name, operator="is_null_or_in" if null else "is_in", values=retained
            )
        ]
    if null:
        return [
            PredicateCondition(column=name, operator="ne_missing", value=x) for x in sorted(deny)
        ]
    if deny:
        return [PredicateCondition(column=name, operator="not_in", values=tuple(sorted(deny)))]
    return [PredicateCondition(column=name, operator="is_not_null")]


def _join(conditions: Sequence[PredicateCondition]) -> PredicateNode:
    # Canonical order; an equality already entails side conditions on the same
    # categorical column along a fitted path (e.g. "not A AND B" is just "B").
    by_column: dict[str, list[PredicateCondition]] = defaultdict(list)
    for c in conditions:
        by_column[c.column].append(c)
    keep = []
    for group in by_column.values():
        fixed = next((c for c in group if c.operator in ("eq", "is_null")), None)
        if fixed is not None:
            keep.append(fixed)
            continue
        if all(
            not c.numeric and c.operator in ("is_not_null", "ne_missing", "is_null_or_in", "not_in")
            for c in group
        ):
            keep.extend(_category_intersection(group))
        else:
            for op in ("f32_le", "f32_gt"):
                bounds = [c for c in group if c.operator == op]
                if bounds:
                    # Multiple splits on the same imputed column: retain the tightest.
                    pick = min if op == "f32_le" else max

                    def threshold(c: PredicateCondition) -> float:
                        assert isinstance(c.value, (int, float))
                        return c.value

                    keep.append(pick(bounds, key=threshold))
            keep.extend(c for c in group if c.operator not in ("f32_le", "f32_gt"))
    unique = {c.model_dump_json(): c for c in keep}
    children = tuple(unique[k] for k in sorted(unique))
    return children[0] if len(children) == 1 else PredicateAnd(children=children)


@dataclass
class _Design:
    scans: list[PredicateNode]
    dimensions: list[_Dimension]
    columns: list[NDArray[np.float32]]
    notes: list[str]


def _design(frame: pl.DataFrame, features: Sequence[str], cfg: EvalConfig, tree: bool) -> _Design:
    design = _Design([], [], [], [])

    def indicator(zero: PredicateCondition, one: PredicateCondition) -> None:
        if tree:
            design.dimensions.append(_Dimension(one.column, zero=zero, one=one))
            bits = frame.select(predicate_expr(one)).to_series().fill_null(False)
            design.columns.append(bits.to_numpy().astype(np.float32))

    for name in features:
        series = frame[name]
        numeric = series.dtype.is_float() or series.dtype.is_integer()
        missing = PredicateCondition(column=name, operator="is_null", numeric=numeric)
        present = PredicateCondition(column=name, operator="is_not_null", numeric=numeric)
        design.scans.append(missing)
        indicator(present, missing)
        if numeric:
            raw = series.cast(pl.Float64).to_numpy()
            observed = raw[~np.isnan(raw)]
            if observed.size == 0:
                continue
            if not np.all(np.isfinite(observed)):
                design.notes.append(f"{name}: nonfinite numeric values; omitted numeric cuts.")
                continue
            q = np.unique(np.quantile(observed, np.arange(1, cfg.scan_bins) / cfg.scan_bins))
            cuts = [float(t) for t in q if t > observed.min()]
            for i in range(len(cuts) + 1):
                bounds: list[PredicateCondition] = []
                if i:
                    bounds.append(
                        PredicateCondition(
                            column=name, operator="ge", value=cuts[i - 1], numeric=True
                        )
                    )
                if i < len(cuts):
                    bounds.append(
                        PredicateCondition(column=name, operator="lt", value=cuts[i], numeric=True)
                    )
                design.scans.append(_join(bounds) if bounds else present)
            if tree:
                if np.max(np.abs(observed)) > np.finfo(np.float32).max:
                    design.notes.append(f"{name}: beyond Float32 range; omitted tree value column.")
                    continue
                median = float(np.float32(np.median(observed)))
                design.dimensions.append(_Dimension(name, impute=median))
                # Cast from the original dtype. Int64 -> Float64 -> Float32
                # can double-round on the wrong side of a fitted threshold.
                f32 = series.cast(pl.Float32).to_numpy()
                design.columns.append(np.where(np.isnan(f32), np.float32(median), f32))
        elif series.dtype in (pl.String, pl.Categorical, pl.Enum, pl.Boolean, pl.Null):
            levels = series.cast(pl.String) if series.dtype in (pl.Categorical, pl.Enum) else series
            retained: tuple[Label, ...] = tuple(
                levels.rename("level")
                .drop_nulls()
                .value_counts(name="n")
                .sort(["n", "level"], descending=[True, False])
                .head(cfg.category_limit)
                .get_column("level")
                .to_list()
            )
            for value in retained:
                eq = PredicateCondition(column=name, operator="eq", value=value)
                design.scans.append(eq)
                indicator(PredicateCondition(column=name, operator="ne_missing", value=value), eq)
            if retained:
                frozen_set = tuple(sorted(retained))
                other = PredicateCondition(column=name, operator="not_in", values=frozen_set)
                design.scans.append(other)
                indicator(
                    PredicateCondition(column=name, operator="is_null_or_in", values=frozen_set),
                    other,
                )
        else:
            design.notes.append(
                f"{name}: unsupported feature dtype {series.dtype}; missingness only."
            )
    return design


def _paths(
    model: DecisionTreeRegressor, dimensions: Sequence[_Dimension]
) -> Iterator[tuple[int, PredicateNode]]:
    tree = model.tree_

    def walk(
        node: int, path: tuple[PredicateCondition, ...]
    ) -> Iterator[tuple[int, PredicateNode]]:
        if path:
            yield node, _join(path)
        if tree.children_left[node] >= 0:
            dim = dimensions[tree.feature[node]]
            threshold = float(tree.threshold[node])
            for left, child in (
                (True, tree.children_left[node]),
                (False, tree.children_right[node]),
            ):
                yield from walk(int(child), (*path, dim.branch(threshold, left=left)))

    yield from walk(0, ())


def discover(
    frame: pl.DataFrame,
    features: Sequence[str],
    badness: ArrayLike,
    eligible_discovery: ArrayLike,
    *,
    full_discovery_n: int,
    config: EvalConfig,
    sample_weights: ArrayLike | None = None,
) -> tuple[list[Candidate], tuple[str, ...]]:
    mask = np.asarray(eligible_discovery, dtype=bool)
    loss = np.asarray(badness, dtype=float)
    if mask.shape != (frame.height,) or loss.shape != mask.shape:
        raise ValueError("eligible mask and badness must align with frame")
    w_all = None if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if w_all is not None and w_all.shape != mask.shape:
        raise ValueError("sample_weights must align with frame")
    loss = loss[mask]
    w = w_all[mask] if w_all is not None else None
    if not len(loss):
        return [], ("No eligible Discovery observations.",)
    if not features:
        return [], ("No effective feature columns.",)
    data = frame.select(pl.selectors.by_name(*features)).filter(mask)
    if not np.isfinite(loss).all():
        raise ValueError("eligible Discovery badness must be finite")
    w_total = float(w.sum()) if w is not None else 0.0
    if w is not None and w_total <= 0.0:
        return [], ("Eligible Discovery rows have zero total weight.",)
    baseline = float(np.sum(w * loss) / w_total) if w is not None else float(loss.mean())
    min_leaf = max(50, math.ceil(0.02 * full_discovery_n))
    tree = len(loss) >= 2 * min_leaf
    design = _design(data, features, config, tree)
    family: dict[str, Candidate] = {}

    def propose(node: PredicateNode, source: str) -> None:
        key = node.model_dump_json()
        if key in family:
            c = family[key]
            family[key] = replace(c, sources=tuple(sorted({*c.sources, source})))
            return
        members = data.select(predicate_expr(node)).to_series().fill_null(False).to_numpy()
        support = int(members.sum())
        if support < config.min_slice_support or support == len(loss):
            return
        if w is not None:
            ws = float(w[members].sum())
            if ws <= 0.0 or ws >= w_total:
                return
            mean = float(np.sum(w[members] * loss[members]) / ws)
            w_sup: float | None = ws
        else:
            mean = float(loss[members].mean())
            w_sup = None
        if mean > baseline:
            family[key] = Candidate(
                node, predicate_label(node), (source,), support, mean, mean - baseline, w_sup
            )

    for node in design.scans:
        propose(node, "scan")
    if tree and design.columns:
        fitted = DecisionTreeRegressor(
            max_depth=config.max_slice_depth, min_samples_leaf=min_leaf, random_state=config.seed
        )
        fitted.fit(np.column_stack(design.columns), loss, sample_weight=w)
        for _, node in _paths(fitted, design.dimensions):
            propose(node, "tree")
    elif not tree:
        design.notes.append(f"Tree omitted: need {2 * min_leaf} eligible Discovery observations.")
    ranked = sorted(
        family.values(), key=lambda c: (-c.lift, -c.support, c.predicate.model_dump_json())
    )
    return ranked[: config.max_candidates], tuple(design.notes)
