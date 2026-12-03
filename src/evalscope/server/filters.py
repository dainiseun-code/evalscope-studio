"""Compile Explorer chips to a full-frame mask and portable Python snippets."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import reduce

import polars as pl

from ..evaluation import AnalysisContext
from ..metrics.slice_discovery import Partition, partition
from ..models import (
    ConfusionFilter,
    DecisionFilter,
    DisagreementFilter,
    FeatureFilter,
    PredicateCondition,
    PredicateNode,
    RowFilter,
    SearchFilter,
    SliceFilter,
)
from ..predicates import PredicatePlan, compile_predicate
from ..predicates import literal_column_name as _polars_name


@dataclass(frozen=True, slots=True)
class FilterPlan:
    """Use expr on the untouched base frame; use the snippets on the aligned input."""

    expr: pl.Expr
    polars_setup: str
    pandas_setup: str
    polars_expr: str
    pandas_expr: str


_PREREQUISITE = (
    "# df is the full aligned table in original base row order, before filtering or sorting."
)

# The server calls the production splitter. This portable spelling must mirror its
# assignment, including empty masks on unavailable splits, without importing evalscope.
_REPLAY = """\
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

def _es_holdout(y, groups, seed):
    discovery = np.zeros(len(y), dtype=bool)
    verification = np.zeros(len(y), dtype=bool)
    try:
        if groups is None:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            di, vi = next(splitter.split(y, y))
        else:
            if len(np.unique(groups)) < 2:
                raise ValueError("at least two independent groups are required")
            splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
            di, vi = next(splitter.split(y, y, groups))
        if len(di) == 0 or len(vi) == 0:
            raise ValueError("empty partition")
        discovery[di], verification[vi] = True, True
    except ValueError:
        pass
    return discovery, verification\
"""


_REPLAY_REGRESSION = """\
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

def _es_holdout(y, groups, seed):
    discovery = np.zeros(len(y), dtype=bool)
    verification = np.zeros(len(y), dtype=bool)
    try:
        if groups is None:
            splitter = ShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            di, vi = next(splitter.split(y))
        else:
            if len(np.unique(groups)) < 2:
                raise ValueError("at least two independent groups are required")
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            di, vi = next(splitter.split(y, y, groups))
        if len(di) == 0 or len(vi) == 0:
            raise ValueError("empty partition")
        discovery[di], verification[vi] = True, True
    except ValueError:
        pass
    return discovery, verification\
"""


def prediction_columns(context: AnalysisContext) -> dict[str, str]:
    """Names of model columns in the public aligned input, without clobbering base columns."""
    dataset = context.dataset
    used = set(dataset.base_schema)
    result = {}
    for model in dataset.metadata.models:
        column = model.column
        # The loader shares the same mapping for in-table models and uses a separate
        # mapping per prediction file (even when that file has an identical schema).
        if dataset.model_schemas[model.name] is not dataset.base_schema:
            if column in used:
                column = model.name
                index = 1
                while column in used:
                    column = f"{model.name}_{index}"
                    index += 1
            used.add(column)
        result[model.name] = column
    return result


def truth_plan(context: AnalysisContext) -> PredicatePlan:
    """Encode positive truth using the loader's typed label mapping."""
    metadata = context.dataset.metadata
    name = metadata.y_true
    p_name = _polars_name(name)
    if metadata.task == "regression" or metadata.label_mapping is None:
        return PredicatePlan(
            pl.col(p_name).cast(pl.Float64),
            f"pl.col({p_name!r}).cast(pl.Float64)",
            f"df[{name!r}].astype('float64')",
        )
    positive = metadata.label_mapping.positive
    return PredicatePlan(
        pl.col(p_name) == pl.lit(positive),
        f"(pl.col({p_name!r}) == pl.lit({positive!r}))",
        f"(df[{name!r}] == {positive!r})",
    )


def _constant(value: bool) -> PredicatePlan:
    return PredicatePlan(
        pl.repeat(value, pl.len()),
        f"pl.repeat({value!r}, pl.len())",
        f"pd.Series({value!r}, index=df.index, dtype=bool)",
    )


def _not(plan: PredicatePlan) -> PredicatePlan:
    return PredicatePlan(~plan.expr, f"(~{plan.polars})", f"(~{plan.pandas})")


def _combine(parts: Sequence[PredicatePlan], *, conjunction: bool = True) -> PredicatePlan:
    if not parts:
        return _constant(conjunction)
    if len(parts) == 1:
        return parts[0]
    op, symbol = (operator.and_, " & ") if conjunction else (operator.or_, " | ")
    return PredicatePlan(
        reduce(op, (part.expr for part in parts)),
        "(" + symbol.join(f"({part.polars})" for part in parts) + ")",
        "(" + symbol.join(f"({part.pandas})" for part in parts) + ")",
    )


def _correct(decision: PredicatePlan, truth: PredicatePlan) -> PredicatePlan:
    return PredicatePlan(
        decision.expr == truth.expr,
        f"({decision.polars} == {truth.polars})",
        f"({decision.pandas} == {truth.pandas})",
    )


def decision_plan(context: AnalysisContext, name: str) -> PredicatePlan:
    """Full-frame model decision, before any filtering, reordering, or pagination."""
    if name not in context.points:
        raise ValueError(f"Unknown model: {name!r}")
    point = context.points[name]
    if point.method == "all_negative" or (point.method == "capacity" and not point.capacity_rows):
        return _constant(False)
    dataset = context.dataset
    column = prediction_columns(context)[name]
    p_name = _polars_name(column)
    if dataset.model_schemas[name] is dataset.base_schema:
        score = pl.col(p_name).cast(pl.Float64)
    else:
        # The server frame is the untouched base. The loader has already aligned the
        # scores in a lossless one-to-one join; don't add helper columns to the table.
        score = pl.lit(pl.Series(dataset.scores[name]))
    p_score = f"pl.col({p_name!r}).cast(pl.Float64)"
    d_score = f"df[{column!r}].astype('float64')"
    if point.method == "hard_label":
        # Hard predictions are 0/1 decisions irrespective of the original truth labels.
        return PredicatePlan(score == 1, f"({p_score} == 1)", f"({d_score} == 1)")
    if point.method == "threshold":
        assert point.threshold is not None
        return PredicatePlan(
            score >= point.threshold,
            f"({p_score} >= {point.threshold!r})",
            f"({d_score} >= {point.threshold!r})",
        )
    assert point.cutoff is not None and point.tie_ordinal is not None
    cutoff, tie = point.cutoff, point.tie_ordinal
    return PredicatePlan(
        (score > cutoff) | ((score == cutoff) & (pl.int_range(pl.len()) <= tie)),
        f"(({p_score} > {cutoff!r}) | (({p_score} == {cutoff!r})"
        f" & (pl.int_range(pl.len()) <= {tie})))",
        f"(({d_score} > {cutoff!r}) | (({d_score} == {cutoff!r})"
        f" & pd.Series(range(len(df)), index=df.index).le({tie})))",
    )


def _validate_columns(node: PredicateNode, columns: set[str]) -> None:
    if isinstance(node, PredicateCondition):
        if node.column not in columns:
            raise ValueError(f"Unknown predicate column: {node.column!r}")
    else:
        for child in node.children:
            _validate_columns(child, columns)


@dataclass(slots=True)
class _Compiler:
    context: AnalysisContext
    truth: PredicatePlan
    partitions: dict[int, Partition] = field(default_factory=dict)
    decisions: dict[str, PredicatePlan] = field(default_factory=dict)

    def decision(self, model: str) -> PredicatePlan:
        if model not in self.decisions:
            self.decisions[model] = decision_plan(self.context, model)
        return self.decisions[model]

    def rule(self, predicate: PredicateNode) -> PredicatePlan:
        _validate_columns(predicate, set(self.context.dataset.base_schema))
        return compile_predicate(predicate)

    def holdout(self, selection: SliceFilter) -> PredicatePlan:
        seed = selection.seed if selection.seed is not None else self.context.config.seed
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError("Slice seed must be between 0 and 2**32 - 1")
        dataset = self.context.dataset
        task = dataset.metadata.task
        if seed not in self.partitions:
            target = dataset.target_values if task == "regression" else dataset.y
            self.partitions[seed] = partition(target, dataset.groups, seed, task=task)
        assignment = self.partitions[seed]
        if selection.population == "verification":
            mask, side = assignment.verification, 1
        else:
            mask, side = assignment.discovery, 0
        return PredicatePlan(
            pl.lit(pl.Series(mask)),
            f"pl.lit(pl.Series(_es_split_{seed}[{side}]))",
            f"pd.Series(_es_split_{seed}[{side}], index=df.index)",
        )

    def search(self, selection: SearchFilter) -> PredicatePlan:
        schema = self.context.dataset.base_schema
        text_types = (pl.String, pl.Categorical, pl.Enum, pl.Null)
        columns = selection.columns or tuple(
            column for column, dtype in schema.items() if dtype in text_types
        )
        parts = []
        for name in columns:
            if name not in schema:
                raise ValueError(f"Unknown search column: {name!r}")
            if schema[name] not in text_types:
                raise ValueError(f"Search column {name!r} must be a text column")
            text = selection.text
            p_name = _polars_name(name)
            expr = pl.col(p_name).cast(pl.String).str.contains(text, literal=True).fill_null(False)
            parts.append(
                PredicatePlan(
                    expr,
                    f"pl.col({p_name!r}).cast(pl.String).str.contains({text!r}, literal=True)"
                    ".fill_null(False)",
                    f"df[{name!r}].astype('string').str.contains({text!r}, regex=False, na=False)",
                )
            )
        return _combine(parts, conjunction=False)

    def chip(self, selection: RowFilter) -> PredicatePlan:
        task = self.context.dataset.metadata.task
        if isinstance(selection, (DecisionFilter, ConfusionFilter, DisagreementFilter)):
            if task == "regression":
                raise ValueError("Classification filters are not valid for regression")
        if isinstance(selection, DecisionFilter):
            decision = self.decision(selection.model)
            return decision if selection.positive else _not(decision)
        if isinstance(selection, ConfusionFilter):
            decision = self.decision(selection.model)
            return _combine(
                (
                    self.truth if selection.cell in ("TP", "FN") else _not(self.truth),
                    decision if selection.cell in ("TP", "FP") else _not(decision),
                )
            )
        if isinstance(selection, DisagreementFilter):
            if selection.a == selection.b:
                raise ValueError("Disagreement requires two distinct models")
            a = _correct(self.decision(selection.a), self.truth)
            b = _correct(self.decision(selection.b), self.truth)
            return _combine(
                (
                    a if selection.quadrant in ("both_right", "only_a_right") else _not(a),
                    b if selection.quadrant in ("both_right", "only_b_right") else _not(b),
                )
            )
        if isinstance(selection, SearchFilter):
            return self.search(selection)
        if isinstance(selection, FeatureFilter):
            return self.rule(selection.predicate)
        parts = [self.rule(selection.predicate)]
        if selection.lens == "fnr":
            if task == "regression":
                raise ValueError("FNR slice filter is not valid for regression")
            parts.append(self.truth)
        elif selection.lens == "fpr":
            if task == "regression":
                raise ValueError("FPR slice filter is not valid for regression")
            parts.append(_not(self.truth))
        if selection.population != "all":
            parts.append(self.holdout(selection))
        return _combine(parts)

    def setup(self) -> tuple[str, str]:
        dataset = self.context.dataset
        metadata = dataset.metadata
        p_setup = ["import polars as pl", "", _PREREQUISITE]
        d_setup = ["import pandas as pd", "", _PREREQUISITE]
        columns = prediction_columns(self.context)
        for model in metadata.models:
            if dataset.model_schemas[model.name] is not dataset.base_schema:
                comment = (
                    f"# Join model {model.name!r} one-to-one on {metadata.id_col!r}, preserving "
                    f"base order; put its {model.column!r} in {columns[model.name]!r}."
                )
                p_setup.append(comment)
                d_setup.append(comment)
        if self.partitions:
            note = "# Replay the evaluation split using the same scikit-learn version."
            replay_code = _REPLAY_REGRESSION if metadata.task == "regression" else _REPLAY
            y_dtype = "float" if metadata.task == "regression" else "bool"
            p_setup.extend(
                (
                    note,
                    "",
                    replay_code,
                    "",
                    f"_es_y = df.select({self.truth.polars}).to_series().to_numpy()",
                )
            )
            d_setup.extend(
                (
                    note,
                    "",
                    replay_code,
                    "",
                    f"_es_y = {self.truth.pandas}.to_numpy(dtype={y_dtype})",
                )
            )
            if (group := metadata.group_col) is not None:
                p_setup.extend(
                    (
                        f"_es_keys = df.get_column({group!r}).alias('_key').to_frame()",
                        "_es_lookup = _es_keys.unique(maintain_order=True).with_row_index('_code')",
                        "_es_groups = _es_keys.join(_es_lookup, on='_key', how='left',",
                        "    validate='m:1', maintain_order='left')['_code'].to_numpy()",
                        "_es_groups = _es_groups.astype(np.int64, copy=False)",
                    )
                )
                d_setup.append(
                    f"_es_groups = pd.factorize(df[{group!r}], sort=False)[0]"
                    ".astype(np.int64, copy=False)"
                )
            else:
                p_setup.append("_es_groups = None")
                d_setup.append("_es_groups = None")
            for seed in self.partitions:
                line = f"_es_split_{seed} = _es_holdout(_es_y, _es_groups, {seed})"
                p_setup.append(line)
                d_setup.append(line)
        return "\n".join(p_setup), "\n".join(d_setup)


def compile_filters(context: AnalysisContext, filters: Sequence[RowFilter]) -> FilterPlan:
    """Compile independent chips with AND; apply the result before sorting/pagination.

    Search is a case-sensitive substring match over text columns (all text
    columns by default); a null never matches. The caller owns chip replacement.
    """
    compiler = _Compiler(context, truth_plan(context))
    plan = _combine([compiler.chip(selection) for selection in filters])
    polars_setup, pandas_setup = compiler.setup()
    return FilterPlan(plan.expr, polars_setup, pandas_setup, plan.polars, plan.pandas)
