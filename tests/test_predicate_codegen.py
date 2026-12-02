from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pydantic import TypeAdapter

from evalscope.models import PredicateAnd, PredicateCondition, PredicateNode, PredicateOr
from evalscope.predicates import compile_predicate

AST = TypeAdapter(PredicateNode)


def test_arrow_nan_is_missing_even_with_valid_arrow_bitmap():
    frame = pl.DataFrame({"x": [float("nan"), None, 1.0, 2.0]})
    df = frame.to_pandas(use_pyarrow_extension_array=True)
    for op, expected in [
        ("is_null", [True, True, False, False]),
        ("is_not_null", [False, False, True, True]),
    ]:
        plan = compile_predicate(PredicateCondition(column="x", operator=op, numeric=True))
        assert frame.select(plan.expr).to_series().to_list() == expected
        assert eval(plan.pandas, {"df": df}).tolist() == expected


@pytest.mark.parametrize("dtype", ["object", "string[pyarrow]", "category"])
@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ({"operator": "ne_missing", "value": "X"}, [1, 2, 3, 4]),
        ({"operator": "is_not_null"}, [0, 1, 2, 4]),
        ({"operator": "is_null_or_in", "values": ("X", "Y")}, [0, 1, 3]),
        ({"operator": "not_in", "values": ("X", "Y")}, [2, 4]),
        ({"operator": "is_in", "values": ("X",)}, [0]),
        ({"operator": "eq", "value": "pl.col('trap')"}, [4]),
    ],
)
def test_tree_indicator_truth_tables_survive_serialization(condition, dtype, expected):
    name = 'category "with quotes"'
    values = ["X", "Y", "unseen in Discovery", None, "pl.col('trap')"]
    frame = pl.DataFrame({name: values, "row": range(len(values))})
    pdf = pd.DataFrame({name: pd.Series(values, dtype=dtype), "row": range(len(values))})
    leaf = PredicateCondition(column=name, **condition)
    plan = compile_predicate(AST.validate_json(AST.dump_json(leaf)))
    assert frame.filter(plan.expr)["row"].to_list() == expected
    assert frame.filter(eval(plan.polars, {"pl": pl}))["row"].to_list() == expected
    assert pdf.loc[eval(plan.pandas, {"df": pdf}), "row"].to_list() == expected


def test_nested_float32_and_imputed_routes_compare_to_double_split():
    # The next representable Float32 after 1 is just above this midpoint.
    midpoint = 1 + 2**-24
    frame = pl.DataFrame(
        {
            "x": [
                1.00000001,
                float(np.nextafter(np.float32(1), np.float32(2))),
                None,
                float("nan"),
                3.0,
            ],
            "tag": ["ordinary", "ordinary", "ordinary", None, "other"],
            "row": range(5),
        }
    )
    rule = PredicateOr(
        children=(
            PredicateAnd(
                children=(
                    PredicateCondition(column="x", operator="f32_le", value=midpoint, impute=0.5),
                    PredicateCondition(column="tag", operator="ne_missing", value="other"),
                )
            ),
            PredicateCondition(column="x", operator="gt", value=2.0, numeric=True),
        )
    )
    plan = compile_predicate(AST.validate_json(AST.dump_json(rule)))
    pdf = frame.to_pandas()
    assert frame.filter(plan.expr)["row"].to_list() == [0, 2, 3, 4]
    assert frame.filter(eval(plan.polars, {"pl": pl}))["row"].to_list() == [0, 2, 3, 4]
    assert pdf.loc[eval(plan.pandas, {"df": pdf}), "row"].to_list() == [0, 2, 3, 4]
