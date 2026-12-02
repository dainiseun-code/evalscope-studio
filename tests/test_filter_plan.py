from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pydantic import TypeAdapter, ValidationError

from evalscope.evaluation import AnalysisContext, prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.slice_discovery import partition
from evalscope.models import (
    ConfusionFilter,
    DisagreementFilter,
    FeatureFilter,
    OperatingPoint,
    PredicateAnd,
    PredicateCondition,
    RowFilter,
    SearchFilter,
    SliceFilter,
)
from evalscope.server.filters import FilterPlan, compile_filters, decision_plan, prediction_columns


def _masks(plan: FilterPlan, frame: pl.DataFrame, pdf: pd.DataFrame):
    p_ns, d_ns = {"df": frame}, {"df": pdf}
    exec(plan.polars_setup, p_ns)
    exec(plan.pandas_setup, d_ns)
    polars = frame.select(eval(plan.polars_expr, p_ns)).to_series().to_numpy()
    pandas = eval(plan.pandas_expr, d_ns).to_numpy(dtype=bool)
    return polars, pandas, p_ns, d_ns


def _expect(
    context: AnalysisContext,
    filters: list[RowFilter],
    expected: list[str],
    *,
    frame: pl.DataFrame | None = None,
    pdf: pd.DataFrame | None = None,
):
    plan = compile_filters(context, filters)
    base = context.dataset.frame
    if frame is None:
        frame = base
    if pdf is None:
        pdf = frame.to_pandas()
    # Test positional replay even in a pandas frame without an ordinal-like index.
    pdf.index = ["same-index"] * len(pdf)
    p, d, _, _ = _masks(plan, frame, pdf)
    assert base.filter(plan.expr)["id"].to_list() == expected
    assert frame.filter(pl.Series(p))["id"].to_list() == expected
    assert pdf.loc[d, "id"].tolist() == expected


def test_six_row_oracle_and_chips():
    context = prepare_context(
        load_dataset(
            pl.DataFrame(
                {
                    "id": ["r1", "r2", "r3", "r4", "r5", "r6"],
                    "y": [1, 1, 1, 0, 0, 0],
                    "A": [0.90, 0.40, 0.20, 0.80, 0.30, 0.10],
                    "B": [0.85, 0.70, 0.10, 0.40, 0.60, 0.05],
                }
            ),
            y_true="y",
            models={"A": "A", "B": "B"},
            id_col="id",
        )
    )
    for value, ids in (
        ("both_right", ["r1", "r6"]),
        ("only_a_right", ["r5"]),
        ("only_b_right", ["r2", "r4"]),
        ("both_wrong", ["r3"]),
    ):
        _expect(context, [DisagreementFilter(a="A", b="B", quadrant=value)], ids)
    for value, ids in (
        ("TP", ["r1"]),
        ("FP", ["r4"]),
        ("FN", ["r2", "r3"]),
        ("TN", ["r5", "r6"]),
    ):
        _expect(context, [ConfusionFilter(model="A", cell=value)], ids)
    both_right = DisagreementFilter(a="A", b="B", quadrant="both_right")
    _expect(context, [both_right, SearchFilter(text="r1", columns=("id",))], ["r1"])
    _expect(context, [both_right, SearchFilter(text="r2", columns=("id",))], [])
    _expect(context, [], ["r1", "r2", "r3", "r4", "r5", "r6"])
    with pytest.raises(ValueError, match="Unknown model"):
        compile_filters(context, [ConfusionFilter(model="Z", cell="FN")])
    with pytest.raises(ValueError, match="two distinct"):
        compile_filters(context, [DisagreementFilter(a="A", b="A", quadrant="both_wrong")])
    with pytest.raises(ValueError, match="Unknown search column"):
        compile_filters(context, [SearchFilter(text="r", columns=("unknown",))])
    with pytest.raises(ValueError, match="Unknown predicate column"):
        compile_filters(
            context,
            [FeatureFilter(predicate=PredicateCondition(column="unknown", operator="is_null"))],
        )
    with pytest.raises(ValidationError):
        TypeAdapter(RowFilter).validate_python({"kind": "confusion", "model": "A", "cell": "fn"})


def test_thresholds_and_top_k_use_actual_metadata_and_unfiltered_ordinal():
    truth, positive, score = "truth \"' label", 'yes "it\'s so"', "prediction 'prob'"
    frame = pl.DataFrame(
        {
            "id": ["009", "001", "006", "004", "003"],
            truth: [positive, "no", positive, "no", positive],
            score: [0.5, 0.7, 0.5, 0.5, 0.5],
            "hard": [False, True, True, False, False],
            "_es_y": ["remove", "remove", "keep", "keep", "keep"],
            "_es_split_42": [1, 1, 1, 1, 1],
            "__evalscope_ordinal": [-3] * 5,
        }
    )
    dataset = load_dataset(
        frame,
        y_true=truth,
        models={"A'": f"{score}:prob", "B": "hard"},
        pos_label=positive,
        id_col="id",
    )
    point = OperatingPoint(
        model="A'",
        method="capacity",
        decision_rule="top_k",
        capacity_rows=3,
        tie_rule="base_order",
        cutoff=0.5,
        tie_ordinal=2,
    )
    context = prepare_context(dataset, operating_points={"A'": point})
    assert frame.select(decision_plan(context, "A'").expr).to_series().to_list() == [
        True,
        True,
        True,
        False,
        False,
    ]
    _expect(context, [ConfusionFilter(model="B", cell="TP")], ["006"])
    _expect(
        context,
        [
            SearchFilter(text="keep", columns=("_es_y",)),
            ConfusionFilter(model="A'", cell="TP"),
        ],
        ["006"],
    )
    for point in (
        OperatingPoint(model="A'", method="all_negative", decision_rule="never"),
        OperatingPoint(
            model="A'",
            method="capacity",
            decision_rule="top_k",
            capacity_rows=0,
            tie_rule="base_order",
        ),
    ):
        context = prepare_context(dataset, operating_points={"A'": point})
        _expect(context, [DisagreementFilter(a="A'", b="B", quadrant="only_b_right")], ["006"])


def test_joined_predictions_get_nonconflicting_documented_names():
    frame = pl.DataFrame(
        {
            "id": ["002", "001", "099"],
            "y": [True, False, True],
            "score": [0.4, 0.7, 0.3],
            "A": [1, 1, 1],
        }
    )
    a = pl.DataFrame({"id": ["099", "002", "001"], "score": [0.7, 0.1, 0.2]})
    b = pl.DataFrame({"id": ["001", "002", "099"], "score": [0.8, 0.7, 0.1]})
    context = prepare_context(
        load_dataset(
            base=frame, model_files={"A": (a, "score"), "B": (b, "score")}, y_true="y", id_col="id"
        )
    )
    assert prediction_columns(context) == {"A": "A_1", "B": "B"}
    aligned = frame.with_columns(pl.Series("A_1", [0.1, 0.2, 0.7]), pl.Series("B", [0.7, 0.8, 0.1]))
    filters = [DisagreementFilter(a="A", b="B", quadrant="only_a_right")]
    plan = compile_filters(context, filters)
    assert "'score' in 'A_1'" in plan.polars_setup
    _expect(context, filters, ["001", "099"], frame=aligned)


@pytest.mark.parametrize(
    "group_kind", [None, "numeric", "object", "string[pyarrow]", "category", "ns"]
)
@pytest.mark.parametrize(("population", "lens"), [("discovery", "fnr"), ("verification", "fpr")])
def test_copied_partition_exactly_replays_production(group_kind, population, lens):
    group = "grp \"' locale"
    values = ["å", "é", "e\u0301", "I", "ı", "2", "10", "ß", "ss", "a", "A", "ñ"]
    indices = [8, 0, 3, 6, 1, 4, 11, 5, 2, 9, 10, 7]
    order = indices + indices[::-1] + indices
    n = len(order)
    data = {
        "id": [f"{i:03}" for i in range(n)],
        "truth": [i % 3 == 0 for i in range(n)],
        "score": [0.1] * n,
        "x": [1] * n,
        "_es_groups": [2] * n,
        "_es_holdout": ["fake"] * n,
    }
    frame = pl.DataFrame(data)
    if group_kind == "numeric":
        frame = frame.with_columns(pl.Series(group, order, dtype=pl.UInt64))
    elif group_kind == "ns":
        frame = frame.with_columns(
            pl.Series(group, [1_700_000_000_000_000_000 + i for i in order]).cast(pl.Datetime("ns"))
        )
    elif group_kind is not None:
        frame = frame.with_columns(pl.Series(group, [values[i] for i in order]))
        if group_kind == "category":
            frame = frame.with_columns(pl.col(group).cast(pl.Categorical))
    pdf = frame.to_pandas()
    if group_kind == "category":
        pdf[group] = pd.Categorical(pdf[group], categories=sorted(values), ordered=True)
    elif group_kind in ("object", "string[pyarrow]"):
        pdf[group] = pdf[group].astype(group_kind)
    dataset = load_dataset(
        frame,
        y_true="truth",
        models={"A": "score"},
        id_col="id",
        group_col=group if group_kind is not None else None,
    )
    context = prepare_context(dataset)
    predicate = PredicateCondition(column="x", operator="ge", value=1)
    selection = SliceFilter(predicate=predicate, population=population, lens=lens, seed=127)
    plan = compile_filters(context, [selection])
    assignment = partition(dataset.y, dataset.groups, 127)
    p, d, p_ns, d_ns = _masks(plan, frame, pdf)
    for ns in (p_ns, d_ns):
        if dataset.groups is not None:
            assert np.array_equal(ns["_es_groups"], dataset.groups)
        assert ns["_es_split_127"][0].tobytes() == assignment.discovery.tobytes()
        assert ns["_es_split_127"][1].tobytes() == assignment.verification.tobytes()
    half = getattr(assignment, population)
    eligible = dataset.y if lens == "fnr" else ~dataset.y
    np.testing.assert_array_equal(p, half & eligible)
    np.testing.assert_array_equal(d, p)
    np.testing.assert_array_equal(frame.select(plan.expr).to_series().to_numpy(), p)
    all_rows = SliceFilter(predicate=predicate, population="all", lens=lens)
    _expect(context, [all_rows], frame.filter(pl.Series(eligible))["id"].to_list(), pdf=pdf)


def test_unavailable_split_replays_empty_without_affecting_all():
    frame = pl.DataFrame({"id": ["a", "b"], "y": [0, 1], "score": [0, 0], "x": [1, 1]})
    context = prepare_context(load_dataset(frame, y_true="y", models={"A": "score"}, id_col="id"))
    predicate = PredicateCondition(column="x", operator="eq", value=1)
    _expect(context, [SliceFilter(predicate=predicate)], [])
    _expect(context, [SliceFilter(predicate=predicate, population="discovery")], [])
    _expect(context, [SliceFilter(predicate=predicate, population="all")], ["a", "b"])


@pytest.mark.parametrize("dtype", ["object", "string[pyarrow]", "category"])
def test_literal_search_and_numeric_categorical_predicates(dtype):
    text_col, numeric_col = "^text \"' name$", "*"
    frame = pl.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f"],
            "y": [True, True, False, False, False, False],
            "score": [0.8, 0.1, 0.2, 0.4, 0.1, 0.5],
            numeric_col: [1.00000001, 2.0, None, 0.0, 0.0, 0.0],
            text_col: ["qu.['", "qu.['", None, "learned", "Qu.['", "unseen"],
        }
    )
    pdf = frame.to_pandas()
    pdf[text_col] = pdf[text_col].astype(dtype)
    context = prepare_context(load_dataset(frame, y_true="y", models={"A": "score"}, id_col="id"))
    _expect(context, [SearchFilter(text=".['")], ["a", "b", "e"], pdf=pdf)
    _expect(context, [SearchFilter(text="qu.['", columns=(text_col,))], ["a", "b"], pdf=pdf)
    for op, extra, ids in (
        ("ne_missing", {"value": "learned"}, ["a", "c", "e", "f"]),
        ("is_not_null", {}, ["a", "d", "e", "f"]),
        ("is_null_or_in", {"values": ("learned",)}, ["c", "d"]),
    ):
        predicate = PredicateAnd(
            children=(
                PredicateCondition(column=numeric_col, operator="f32_le", value=1.0, impute=0.0),
                PredicateCondition(column=text_col, operator=op, **extra),
            )
        )
        _expect(context, [FeatureFilter(predicate=predicate)], ids, pdf=pdf)
