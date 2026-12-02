"""End-to-end population, page, export and standalone code agreement."""

import json
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.thresholds import solve
from evalscope.models import (
    ConfusionFilter,
    DisagreementFilter,
    FeatureFilter,
    PredicateCondition,
    SliceFilter,
)
from evalscope.server.explorer import RowsResult, filtered_frame, query_rows


def replay(result: RowsResult, frame: pl.DataFrame, expected: list[object]) -> None:
    for code, df in [
        (result.polars_code, frame),
        (result.pandas_code, frame.to_pandas()),
    ]:
        env = {"df": df}
        exec(code, env)
        actual = env["result"][result.locator_column]
        assert actual.to_list() == expected


def test_row_oracle_and_matrix_chip_replacement(six_row_oracle: pl.DataFrame) -> None:
    frame = six_row_oracle.with_columns(pl.Series("band", ["H", "L", None, "H", "M", "L"]))
    ctx = prepare_context(load_dataset(frame, y_true="y", models={"A": "A", "B": "B"}, id_col="id"))
    chip = DisagreementFilter(a="A", b="B", quadrant="only_a_right")
    one = query_rows(ctx, [chip])
    assert one.total == 1 and one.rows[0]["id"] == "r5" and one.sort_model == "B"
    replay(one, frame, ["r5"])
    fn = ConfusionFilter(model="A", cell="FN")
    two = query_rows(ctx, [ConfusionFilter(model="A", cell="TP"), fn], page_size=1)
    assert two.filters == (fn,)
    assert two.total == 2 and two.rows[0]["id"] == "r3"
    assert query_rows(ctx, [fn], page_size=1, page=2).rows[0]["id"] == "r2"
    assert query_rows(ctx, [fn], page_size=1, page=3).rows == ()
    replay(two, frame, ["r3", "r2"])
    assert filtered_frame(ctx, [fn])["id"].to_list() == ["r3", "r2"]
    bins = two.distributions[0].bins
    assert sum(b.overall for b in bins) == 6 and sum(b.selected for b in bins) == 2
    assert bins[-1].bucket == "missing" and bins[-1].selected == 1
    narrower = FeatureFilter(predicate=PredicateCondition(column="A", operator="lt", value=0.3))
    replay(query_rows(ctx, [fn, narrower]), frame, ["r3"])


@pytest.mark.parametrize("desc,expected", [(False, [3, 2, 5, 0, 1, 4]), (True, [2, 5, 3, 0, 1, 4])])
def test_sort_missing_last_and_no_id_locator(desc: bool, expected: list[int]) -> None:
    frame = pl.DataFrame(
        {
            "row_ordinal": ["x"] * 6,
            "p": [0.8, 0.3, 0.4, 0.4, 0.2, 0.7],
            "y": [0, 1, 1, 1, 0, 0],
            "key": [None, np.nan, 3.0, 2.0, None, 3.0],
            "date": [datetime(2020, 1, 1)] * 6,
        }
    )
    ctx = prepare_context(load_dataset(frame, y_true="y", models={"m": "p"}))
    result = query_rows(ctx, sort_by="key", descending=desc, page_size=2)
    assert result.locator_column == "_row_ordinal"
    assert len(result.rows) == 2 and result.total == 6
    json.dumps(result.model_dump(), allow_nan=False)
    assert result.rows[0]["date"] == "2020-01-01T00:00:00"
    assert filtered_frame(ctx, sort_by="key", descending=desc)["_row_ordinal"].to_list() == expected
    replay(result, frame, expected)
    d = next(d for d in result.distributions if d.column == "key")
    assert d.bins[-1].overall == 3
    empty = FeatureFilter(
        predicate=PredicateCondition(column="key", operator="lt", value=0, numeric=True)
    )
    none = query_rows(ctx, [empty])
    assert none.total == 0 and not none.rows
    replay(none, frame, [])


def test_top_k_filter_before_page_and_holdout() -> None:
    n = 64
    frame = pl.DataFrame(
        {
            "score": [0.7] * n,
            "y": [0, 1] * (n // 2),
            "id": np.arange(n),
            "feature'\"": ["rare", "a", None, "missing"] * (n // 4),
        }
    )
    ds = load_dataset(frame, y_true="y", models={"A": "score"}, id_col="id")
    ctx = prepare_context(ds)
    top = solve("A", ctx.prepared["A"], "top_k", capacity_percent=50.0).point
    assert top is not None
    ctx = prepare_context(ds, operating_points={"A": top})
    filters = (
        ConfusionFilter(model="A", cell="FN"),
        SliceFilter(
            predicate=PredicateCondition(
                column="feature'\"", operator="ne_missing", value="missing"
            ),
            population="verification",
            lens="fnr",
            seed=42,
        ),
    )
    result = query_rows(ctx, filters, page_size=1)
    expected = filtered_frame(ctx, filters)["id"].to_list()
    assert expected and all(i % 4 == 1 and i >= 32 for i in expected)
    replay(result, frame, expected)


def test_separate_score_files_align_names_and_hard_order() -> None:
    base = pl.DataFrame({"id": ["a", "b", "c"], "raw": ["X", "Y", "Z"], "y": [0, 1, 1]})
    preds = pl.DataFrame({"id": ["c", "b", "a"], "raw": [0.7, 0.3, 0.92]})
    ctx = prepare_context(
        load_dataset(base=base, model_files={"A": (preds, "raw")}, y_true="y", id_col="id")
    )
    aligned = base.with_columns(pl.Series("A", [0.92, 0.3, 0.7]))
    result = query_rows(ctx)
    assert filtered_frame(ctx).columns == aligned.columns
    replay(result, aligned, ["a", "b", "c"])
    hard = aligned.with_columns(pl.Series("A", [0, 0, 0]))
    ctx = prepare_context(load_dataset(hard, models={"hard": "A"}, y_true="y", id_col="id"))
    replay(query_rows(ctx), hard, ["a", "b", "c"])
    for kwargs in (
        {"model": "missing"},
        {"pair": ("hard", "hard")},
        {"sort_by": "no"},
        {"page": 0},
    ):
        with pytest.raises(ValueError):
            query_rows(ctx, **kwargs)
