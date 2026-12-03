"""Full-population row queries; pagination happens after filtering and stable ordering."""

from __future__ import annotations

import base64
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import JsonValue

from ..config import Contract
from ..evaluation import AnalysisContext
from ..models import (
    ConfusionFilter,
    DecisionFilter,
    DisagreementFilter,
    MulticlassConfusionFilter,
    RowFilter,
)
from .filters import (
    compile_filters,
    decision_plan,
    multiclass_score_columns,
    prediction_columns,
    truth_plan,
)


class DistributionBin(Contract):
    label: str
    overall: int
    selected: int
    bucket: Literal["interval", "value", "other", "missing", "present"]
    left: float | None = None
    right: float | None = None


class Distribution(Contract):
    column: str
    kind: Literal["numeric", "categorical", "presence"]
    bins: tuple[DistributionBin, ...]


class RowsResult(Contract):
    total: int
    page: int
    page_size: int
    rows: tuple[dict[str, JsonValue], ...]
    filters: tuple[RowFilter, ...]
    distributions: tuple[Distribution, ...]
    polars_code: str
    pandas_code: str
    locator_column: str
    sort_model: str | None = None


def _json(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return (value.astimezone(UTC) if value.tzinfo is not None else value).isoformat()
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Decimal):
        return str(value) if value.is_finite() else None
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    return str(value)


def _distributions(
    frame: pl.DataFrame, features: Sequence[str], selected: NDArray[np.bool_]
) -> tuple[Distribution, ...]:
    summaries = []
    for column in features:
        series = frame[column]
        bins: list[DistributionBin] = []
        kind: Literal["numeric", "categorical", "presence"]
        if series.dtype.is_numeric():
            kind = "numeric"
            raw = series.cast(pl.Float64).to_numpy()
            valid = np.isfinite(raw)
            vals = raw[valid]
            missing = ~valid
            if vals.size:
                lo, hi = float(vals.min()), float(vals.max())
                t = np.arange(11) / 10
                # Prefer equal increments (e.g. 1, 1.5, 2, ...) without exposing
                # a nominally integer edge one ulp above the integer. The convex
                # form handles ranges whose difference would overflow Float64.
                grid = np.linspace(lo, hi, 11) if math.isfinite(hi - lo) else lo * (1 - t) + hi * t
                edges = np.unique(grid)
                if len(edges) == 1:
                    edges = np.repeat(edges, 2)
                group = np.searchsorted(edges[1:-1], vals, side="right")
                size = len(edges) - 1
                all_n = np.bincount(group, minlength=size)
                sel_n = np.bincount(group[selected[valid]], minlength=size)
                for i in range(size):
                    a, b = float(edges[i]), float(edges[i + 1])
                    bracket = "]" if i == size - 1 else ")"
                    bins.append(
                        DistributionBin(
                            label=f"[{a:.5g}, {b:.5g}{bracket}",
                            bucket="interval",
                            left=a,
                            right=b,
                            overall=int(all_n[i]),
                            selected=int(sel_n[i]),
                        )
                    )
        elif (
            series.dtype in (pl.String, pl.Boolean, pl.Categorical, pl.Enum, pl.Null)
            or series.dtype.is_temporal()
        ):
            kind = "categorical"
            if isinstance(series.dtype, pl.Duration):
                source = series.to_physical().cast(pl.String) + f" {series.dtype.time_unit}"
            else:
                source = series.cast(pl.String)
            source = source.rename("level")
            missing = source.is_null().to_numpy()
            counts = (
                pl.DataFrame({"level": source, "selected": selected})
                .group_by("level")
                .agg(pl.len().alias("n"), pl.col("selected").sum())
            )
            top = (
                counts.drop_nulls("level")
                .top_k(12, by=["n", "level"], reverse=[False, True])
                .sort(["n", "level"], descending=[True, False])
            )
            for level, n, matched in top.iter_rows():
                bins.append(
                    DistributionBin(label=level, bucket="value", overall=n, selected=matched)
                )
            other_n = len(source) - int(missing.sum()) - sum(b.overall for b in bins)
            if other_n:
                bins.append(
                    DistributionBin(
                        label="Other",
                        bucket="other",
                        overall=other_n,
                        selected=int(np.count_nonzero(selected & ~missing))
                        - sum(b.selected for b in bins),
                    )
                )
        else:
            kind = "presence"
            missing = series.is_null().to_numpy()
            bins.append(
                DistributionBin(
                    label="Present",
                    bucket="present",
                    overall=int((~missing).sum()),
                    selected=int(np.count_nonzero(selected & ~missing)),
                )
            )
        bins.append(
            DistributionBin(
                label="Missing",
                bucket="missing",
                overall=int(missing.sum()),
                selected=int(np.count_nonzero(missing & selected)),
            )
        )
        summaries.append(Distribution(column=column, kind=kind, bins=tuple(bins)))
    return tuple(summaries)


def _sort_model(
    context: AnalysisContext,
    filters: Sequence[RowFilter],
    model: str | None,
    pair: tuple[str, str] | None,
) -> str:
    if pair is not None and (
        len(pair) != 2 or pair[0] == pair[1] or any(m not in context.points for m in pair)
    ):
        raise ValueError("unknown or invalid ordered model pair")
    if model is not None:
        if model not in context.points:
            raise ValueError(f"unknown model {model!r}")
        return model
    for chip in reversed(filters):
        if isinstance(chip, (ConfusionFilter, DecisionFilter, MulticlassConfusionFilter)):
            return chip.model
        if isinstance(chip, DisagreementFilter):
            if chip.quadrant == "only_a_right":
                return chip.b
            if chip.quadrant == "only_b_right":
                return chip.a
            pair = (chip.a, chip.b)
            break
    default = context.config.active_model or next(iter(context.points))
    return pair[0] if pair and default not in pair else default


def _normalize(filters: Sequence[RowFilter]) -> tuple[RowFilter, ...]:
    """A newer selection replaces the previous chip in the same matrix."""
    seen: set[tuple[str, ...]] = set()
    chips = []
    for f in reversed(filters):
        matrix: tuple[str, ...] | None = None
        if isinstance(f, ConfusionFilter):
            matrix = ("confusion", f.model)
        if isinstance(f, MulticlassConfusionFilter):
            matrix = ("multiclass_confusion", f.model)
        if isinstance(f, DecisionFilter):
            matrix = ("decision", f.model)
        if isinstance(f, DisagreementFilter):
            matrix = ("disagreement", f.a, f.b)
        if matrix is not None:
            if matrix in seen:
                continue
            seen.add(matrix)
        chips.append(f)
    return tuple(reversed(chips))


@dataclass
class _Selection:
    frame: pl.DataFrame
    indices: NDArray[np.int64]
    selected: NDArray[np.bool_]
    filters: tuple[RowFilter, ...]
    locator: str
    synthetic: bool
    model: str | None
    polars_code: str
    pandas_code: str

    def rows(self, indices: NDArray[np.int64]) -> pl.DataFrame:
        frame = self.frame[indices]
        if self.synthetic:
            frame = frame.with_columns(pl.Series(self.locator, indices))
        return frame


def _select(
    context: AnalysisContext,
    filters: Sequence[RowFilter],
    model: str | None,
    pair: tuple[str, str] | None,
    sort_by: str | None,
    descending: bool,
) -> _Selection:
    meta = context.dataset.metadata
    frame = context.dataset.frame
    columns = prediction_columns(context)
    mc_columns = multiclass_score_columns(context)
    for name, column in columns.items():
        if context.dataset.model_schemas[name] is not context.dataset.base_schema:
            if meta.task == "multiclass":
                probs = context.dataset.probs.get(name)
                if probs is not None:
                    for col_idx, col_name in enumerate(mc_columns[name]):
                        frame = frame.with_columns(pl.Series(col_name, probs[:, col_idx]))
                else:
                    pred_labels = [
                        meta.class_labels[int(k)] for k in context.dataset.pred_int[name]
                    ]
                    frame = frame.with_columns(pl.Series(mc_columns[name][0], pred_labels))
            else:
                frame = frame.with_columns(pl.Series(column, context.dataset.scores[name]))
    filters = _normalize(filters)
    active = _sort_model(context, filters, model, pair)
    plan = compile_filters(context, filters)
    locator = meta.id_col or "row_ordinal"
    if meta.id_col is None:
        while locator in frame.columns:
            locator = "_" + locator
    if sort_by is not None and sort_by not in frame.columns and sort_by != locator:
        raise ValueError(f"unknown sort column {sort_by!r}")

    # Evaluate the whole-frame expression before narrowing to the page. A literal
    # predicate (e.g. no chips) must also broadcast to every row.
    selected = (
        frame.select(plan.expr.fill_null(False) & pl.int_range(pl.len()).is_not_null())
        .to_series()
        .to_numpy()
    )
    idx = np.flatnonzero(selected)
    common = "# df: aligned input in original evaluation order. Ties retain that order."
    pc = [
        common,
        "import numpy as np",
        "import polars as pl",
        plan.polars_setup,
        f"_match = ({plan.polars_expr}).fill_null(False)",
        "_ix = df.select(pl.int_range(pl.len()).filter(_match)).to_series().to_numpy()",
    ]
    dc = [
        common,
        "import numpy as np",
        "import pandas as pd",
        plan.pandas_setup,
        f"_match = np.asarray({plan.pandas_expr}, dtype=bool)",
        "_ix = np.flatnonzero(np.broadcast_to(_match, (len(df),)))",
    ]
    by_model = None
    if sort_by is not None:
        if sort_by == locator and meta.id_col is None:
            if descending:
                idx = idx[::-1]
                pc.append("_ix = _ix[::-1]")
                dc.append("_ix = _ix[::-1]")
        else:
            col = frame[sort_by]
            if col.dtype.is_nested() or col.dtype == pl.Object:
                raise ValueError(f"unsupported sort dtype {col.dtype}")
            pkey, dkey = f"df[{sort_by!r}]", f"df[{sort_by!r}]"
            if col.dtype.is_float():
                col = col.fill_nan(None)
                pkey += ".fill_nan(None)"
                dkey += ".astype('float64')"  # unify Arrow's distinct valid NaN and null
            if col.dtype in (pl.Categorical, pl.Enum):
                col = col.cast(pl.String)
            if col.dtype == pl.String:
                pkey += ".cast(pl.String)"
                dkey += ".astype('string')"
            idx = (
                pl.DataFrame({"k": col.gather(idx), "i": idx})
                .sort(["k", "i"], descending=[descending, False], nulls_last=True)["i"]
                .to_numpy()
            )
            pc.extend(
                [
                    f"_sort = pl.DataFrame({{'k': {pkey}.gather(_ix), 'i': _ix}})",
                    f"_ix = _sort.sort(['k', 'i'], descending=[{descending}, False], "
                    "nulls_last=True)['i'].to_numpy()",
                ]
            )
            dc.extend(
                [
                    f"_sort = {dkey}.iloc[_ix].reset_index(drop=True)",
                    f"_ix = _ix[_sort.sort_values(ascending={not descending}, "
                    "na_position='last', kind='stable').index.to_numpy()]",
                ]
            )
    else:
        by_model = active
        spec = next(m for m in meta.models if m.name == active)
        if spec.kind == "continuous":
            p = context.dataset.scores[active][idx]
            y_val = context.dataset.target_values[idx]
            key = np.abs(p - y_val)
            idx = idx[np.argsort(-key, kind="stable")]
            truth = truth_plan(context)
            pc.append(f"_y = df.select({truth.polars}).to_series().to_numpy()[_ix]")
            dc.append(f"_y = np.asarray({truth.pandas}, dtype=float)[_ix]")
            lines = [
                f"# Largest absolute errors first for {active!r}.",
                f"_p = df[{columns[active]!r}].to_numpy()[_ix].astype(float)",
                "_key = np.abs(_p - _y)",
                "_ix = _ix[np.argsort(-_key, kind='stable')]",
            ]
            pc.extend(lines)
            dc.extend(lines)
        elif spec.kind == "multiclass_prob":
            probs_arr = context.dataset.probs[active]
            y_int = context.dataset.y_int
            pred_int = context.dataset.pred_int[active]
            assert y_int is not None
            err = pred_int[idx] != y_int[idx]
            p_true = probs_arr[idx, y_int[idx]]
            key = np.where(err, 1.0 - p_true, -1.0)
            idx = idx[np.argsort(-key, kind="stable")]
            label_map = {lbl: c_idx for c_idx, lbl in enumerate(meta.class_labels)}
            cols = mc_columns[active]
            cols_repr = repr(list(cols))
            pc.extend(
                [
                    f"# Errors first for {active!r}: 1 - P(y_true) on misclassified rows.",
                    f"_es_lmap = {label_map!r}",
                    f"_y_i = np.array([_es_lmap[v] for v in df[{meta.y_true!r}].to_list()], "
                    "dtype=np.int64)[_ix]",
                    f"_probs = df.select({cols_repr}).to_numpy().astype(float)[_ix]",
                    "_pred_i = np.argmax(_probs, axis=1)",
                    "_key = np.where("
                    "_pred_i != _y_i, 1.0 - _probs[np.arange(len(_ix)), _y_i], -1.0)",
                    "_ix = _ix[np.argsort(-_key, kind='stable')]",
                ]
            )
            dc.extend(
                [
                    f"# Errors first for {active!r}: 1 - P(y_true) on misclassified rows.",
                    f"_es_lmap = {label_map!r}",
                    f"_y_i = np.array([_es_lmap[v] for v in df[{meta.y_true!r}].tolist()], "
                    "dtype=np.int64)[_ix]",
                    f"_probs = df[{cols_repr}].to_numpy(dtype=float)[_ix]",
                    "_pred_i = np.argmax(_probs, axis=1)",
                    "_key = np.where("
                    "_pred_i != _y_i, 1.0 - _probs[np.arange(len(_ix)), _y_i], -1.0)",
                    "_ix = _ix[np.argsort(-_key, kind='stable')]",
                ]
            )
        elif spec.kind == "multiclass_hard":
            y_int = context.dataset.y_int
            pred_int = context.dataset.pred_int[active]
            assert y_int is not None
            err = (pred_int[idx] != y_int[idx]).astype(np.int64)
            idx = idx[np.argsort(-err, kind="stable")]
            col_h = mc_columns[active][0]
            pc.extend(
                [
                    f"# Misclassified rows first for {active!r}.",
                    f"_err = (df[{col_h!r}].to_numpy()[_ix] != "
                    f"df[{meta.y_true!r}].to_numpy()[_ix]).astype(int)",
                    "_ix = _ix[np.argsort(-_err, kind='stable')]",
                ]
            )
            dc.extend(
                [
                    f"# Misclassified rows first for {active!r}.",
                    f"_err = (df[{col_h!r}].to_numpy()[_ix] != "
                    f"df[{meta.y_true!r}].to_numpy()[_ix]).astype(int)",
                    "_ix = _ix[np.argsort(-_err, kind='stable')]",
                ]
            )
        elif spec.kind == "prob":
            p = context.dataset.scores[active][idx]
            y = context.dataset.y[idx]
            err = context.masks[active][idx] != y
            key = np.where(err, np.where(y, 1 - p, p), -1.0)
            idx = idx[np.argsort(-key, kind="stable")]
            decision = decision_plan(context, active)
            truth = truth_plan(context)
            pc.extend(
                [
                    f"_y = df.select({truth.polars}).to_series().to_numpy()[_ix]",
                    f"_pred = df.select({decision.polars}).to_series().to_numpy()[_ix]",
                ]
            )
            dc.extend(
                [
                    f"_y = np.asarray({truth.pandas}, dtype=bool)[_ix]",
                    f"_pred = np.asarray({decision.pandas}, dtype=bool)[_ix]",
                ]
            )
            lines = [
                f"# Errors first for {active!r}: 1-p for FN, p for FP.",
                f"_p = df[{columns[active]!r}].to_numpy()[_ix].astype(float)",
                "_key = np.where(_pred != _y, np.where(_y, 1-_p, _p), -1.)",
                "_ix = _ix[np.argsort(-_key, kind='stable')]",
            ]
            pc.extend(lines)
            dc.extend(lines)
    pc.append("result = df[_ix]")
    dc.append("result = df.iloc[_ix].copy()")
    if meta.id_col is None:
        pc.append(f"result = result.with_columns(pl.Series({locator!r}, _ix.astype(np.int64)))")
        dc.append(f"result[{locator!r}] = _ix.astype(np.int64)")
    return _Selection(
        frame,
        idx,
        selected,
        tuple(filters),
        locator,
        meta.id_col is None,
        by_model,
        "\n".join(pc),
        "\n".join(dc),
    )


def filtered_frame(
    context: AnalysisContext,
    filters: Sequence[RowFilter] = (),
    *,
    model: str | None = None,
    pair: tuple[str, str] | None = None,
    sort_by: str | None = None,
    descending: bool = False,
) -> pl.DataFrame:
    selection = _select(context, filters, model, pair, sort_by, descending)
    return selection.rows(selection.indices)


def query_rows(
    context: AnalysisContext,
    filters: Sequence[RowFilter] = (),
    *,
    model: str | None = None,
    pair: tuple[str, str] | None = None,
    page: int = 1,
    page_size: int = 20,
    sort_by: str | None = None,
    descending: bool = False,
) -> RowsResult:
    if page < 1 or not 1 <= page_size <= 1000:
        raise ValueError("page must be positive and page_size must be 1–1000")
    s = _select(context, filters, model, pair, sort_by, descending)
    start = (page - 1) * page_size
    rows = s.rows(s.indices[start : start + page_size])
    return RowsResult(
        total=len(s.indices),
        page=page,
        page_size=page_size,
        rows=tuple({k: _json(v) for k, v in row.items()} for row in rows.iter_rows(named=True)),
        filters=s.filters,
        distributions=_distributions(s.frame, context.dataset.features, s.selected),
        polars_code=s.polars_code,
        pandas_code=s.pandas_code,
        locator_column=s.locator,
        sort_model=s.model,
    )
