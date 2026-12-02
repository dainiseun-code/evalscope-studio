"""Serialize fitted paths and compare their rows against sklearn's independent routing."""

import numpy as np
import polars as pl
import pytest
from pydantic import TypeAdapter
from sklearn.tree import DecisionTreeRegressor

from evalscope.config import EvalConfig
from evalscope.metrics.slice_discovery import _design, _paths, discover, partition
from evalscope.models import PredicateNode
from evalscope.predicates import predicate_code, predicate_expr


def _serialized_mask(
    frame: pl.DataFrame, node: PredicateNode, *, nullable_ints: bool = False
) -> np.ndarray:
    typed = TypeAdapter(PredicateNode)
    frozen = typed.validate_json(typed.dump_json(node))
    mask = frame.select(predicate_expr(frozen)).to_series().fill_null(False).to_numpy()
    polars = eval(predicate_code(frozen, "polars"), {"pl": pl})
    np.testing.assert_array_equal(frame.select(polars).to_series().to_numpy(), mask)
    pandas = eval(
        predicate_code(frozen, "pandas"),
        {"df": frame.to_pandas(use_pyarrow_extension_array=nullable_ints)},
    )
    np.testing.assert_array_equal(pandas.to_numpy(), mask)
    return mask


@pytest.mark.parametrize("target", ["A", "OTHER", "MISSING"])
def test_fitted_categorical_zero_and_one_branches(target: str) -> None:
    values = ["A"] * 160 + ["B"] * 140 + ["rare1"] * 48 + ["rare2"] * 39 + [None] * 65
    train = pl.DataFrame({"c": values})
    seen = {"A", "B"}

    def independent(level: str | None) -> str:
        return "MISSING" if level is None else level if level in seen else "OTHER"

    design = _design(train, ["c"], EvalConfig(category_limit=2), tree=True)
    x = np.column_stack(design.columns)
    # Independent one-hot oracle even for rare, unseen or null categories.
    order = ["MISSING", "A", "B", "OTHER"]
    np.testing.assert_array_equal(x, [[independent(v) == k for k in order] for v in values])
    fit = DecisionTreeRegressor(max_depth=1, random_state=13, min_samples_leaf=50)
    fit.fit(x, [independent(v) == target for v in values])
    for vals in (values, ["never seen", None, "A", "B", "rare2"]):
        frame = pl.DataFrame({"c": vals})
        leaves = fit.apply(np.array([[independent(v) == k for k in order] for v in vals]))
        for index, rule in _paths(fit, design.dimensions):
            np.testing.assert_array_equal(_serialized_mask(frame, rule), leaves == index)


def test_numeric_path_casts_before_comparison_and_routes_nan_at_frozen_median() -> None:
    train = pl.DataFrame({"x": [0.0] * 120 + [2.0] * 80})
    design = _design(train, ["x"], EvalConfig(), tree=True)
    x = np.column_stack(design.columns)
    fit = DecisionTreeRegressor(random_state=7, min_samples_leaf=50)
    fit.fit(x, x[:, 1] > 1)
    assert fit.tree_.threshold[0] == 1.0
    held = pl.DataFrame({"x": [None, np.nan, 1.0, 1.00000001, 1.000001, 0.0, 2.0]})
    raw = held["x"].to_numpy()
    test_x = np.column_stack([np.isnan(raw), np.nan_to_num(raw, nan=0.0)])
    for frame, matrix in ((train, x), (held, test_x)):
        leaves = fit.apply(matrix)
        for index, rule in _paths(fit, design.dimensions):
            np.testing.assert_array_equal(_serialized_mask(frame, rule), leaves == index)


def test_wide_int_tree_avoids_double_rounding_with_nullable_probe() -> None:
    base = 2**60
    midpoint = base + 2**36
    probe = midpoint + 1  # above the Float32 midpoint, even though Float64 rounds to it
    train = pl.DataFrame({"x": [base] * 120 + [probe] * 80 + [None] * 10})
    design = _design(train, ["x"], EvalConfig(), tree=True)
    matrix = np.column_stack(design.columns)
    fit = DecisionTreeRegressor(random_state=17, min_samples_leaf=50)
    fit.fit(matrix, [0] * 120 + [1] * 80 + [0] * 10)
    assert fit.tree_.threshold[0] == midpoint

    held = pl.DataFrame({"x": [base, midpoint, probe, None, base + 2**37]})
    # Independently construct sklearn's matrix from exact integer values.
    integers = np.array([base, midpoint, probe, base, base + 2**37], dtype=np.int64)
    inputs = np.column_stack([[0, 0, 0, 1, 0], integers.astype(np.float32)])
    leaves = fit.apply(inputs)
    assert leaves.tolist() == [1, 1, 2, 1, 2]
    for index, rule in _paths(fit, design.dimensions):
        np.testing.assert_array_equal(
            _serialized_mask(held, rule, nullable_ints=True), leaves == index
        )


def test_partition_and_freezing_with_changed_verification_values() -> None:
    rng = np.random.default_rng(281)
    g = np.repeat(np.arange(80), 19)
    y = rng.integers(0, 2, len(g))
    split = partition(y, g, 25)
    d, v = split.discovery, split.verification
    assert split.reason is None and not np.intersect1d(g[d], g[v]).size
    assert np.all(d ^ v)
    assert partition(y, g, 3).identity != split.identity
    values = rng.choice(["a", "b", "c"], len(g))
    numeric = rng.normal(size=len(g))
    badness = np.asarray((values == "a") | (numeric < -1), dtype=float)
    cfg = EvalConfig(min_slice_support=15)
    frame = pl.DataFrame({"cat": values, "x": numeric})
    args = {"full_discovery_n": int(d.sum()), "config": cfg}
    first = discover(frame, ["cat", "x"], badness, d, **args)
    # Replacing only Verification cannot change the cutpoints, encodings, fit or rank.
    second = discover(
        pl.DataFrame({"cat": np.where(v, "z", values), "x": np.where(v, 1e6, numeric)}),
        ["cat", "x"],
        np.where(v, np.nan, badness),
        d,
        **args,
    )
    assert first == second
    assert any(c.sources == ("scan", "tree") for c in first[0])
    unavailable = partition(y, np.zeros_like(g), 25)
    assert unavailable.reason and not (unavailable.discovery | unavailable.verification).any()


def test_positive_internal_path_frozen_alongside_its_leaf() -> None:
    cat = np.repeat(["west", "north", "east", "south"], 240)
    x = np.tile(np.repeat([1, 4], 120), 4)
    losses = np.where(cat == "west", np.where(x < 3, 1.0, 0.5), 0.02)
    frame = pl.DataFrame({"region": cat, "tenure": x})
    cfg = EvalConfig(min_slice_support=120)
    mask = np.ones(len(x), dtype=bool)
    family, _ = discover(frame, frame.columns, losses, mask, full_discovery_n=len(x), config=cfg)
    rules = [(_serialized_mask(frame, c.predicate), c) for c in family]
    assert any(np.array_equal(m, cat == "west") and c.sources == ("scan", "tree") for m, c in rules)
    assert any(np.array_equal(m, (cat == "west") & (x < 3)) and c.support == 120 for m, c in rules)

    # The same eligible rows inside a much larger full half cannot split a tree.
    frame = pl.concat([frame, frame.clear(30000)])
    mask = np.arange(frame.height) < len(x)
    family, notes = discover(
        frame,
        frame.columns,
        np.pad(losses, (0, 30000)),
        mask,
        full_discovery_n=frame.height,
        config=cfg,
    )
    assert all(c.sources == ("scan",) for c in family)
    assert any("Tree omitted" in note for note in notes)
