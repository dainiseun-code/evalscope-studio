"""Snapshot rows share one bounded pool; aggregates and redaction never depend on that pool."""

import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from evalscope import EvalConfig
from evalscope.evaluation import analyze_context, prepare_context
from evalscope.export.projection import project
from evalscope.loader import load_dataset
from evalscope.metrics.slice_discovery import partition
from evalscope.models import (
    ConfusionFilter,
    EvaluationReport,
    PredicateCondition,
    RedactedFilter,
    SearchFilter,
    SliceFilter,
    SliceResult,
    SliceRun,
    SnapshotState,
)
from evalscope.server.explorer import filtered_frame


def test_deterministic_bounded_joint_pool_and_cohort_indices(six_row_oracle: pl.DataFrame) -> None:
    ds = load_dataset(six_row_oracle, y_true="y", models={"A": "A", "B": "B"}, id_col="id")
    ctx = prepare_context(ds, EvalConfig(max_sample_rows=3))
    source = analyze_context(ctx, inference=False, include_slices=False)
    chips = (ConfusionFilter(model="A", cell="FN"),)
    report = project(source, ctx, filters=chips)
    assert report.model_dump_json() == project(source, ctx, filters=chips).model_dump_json()
    assert not source.sample_rows and source._context is ctx and report._context is None
    assert report.leaderboard == source.leaderboard
    assert len({row["id"] for row in report.sample_rows}) == len(report.sample_rows) == 3
    primary = report.cohorts[0]
    assert (
        primary.total == 2
        and primary.filters == chips
        and primary.polars_code
        and primary.pandas_code
    )
    assert [report.sample_rows[i]["id"] for i in primary.sample_indices] == ["r3", "r2"]
    pool_ids = {r["id"] for r in report.sample_rows}
    # All rows; four cells + two decision states per model; four quadrants per direction.
    assert len(report.cohorts) == 1 + (4 + 2) * 2 + 2 * 4
    for c in report.cohorts:
        live = filtered_frame(ctx, c.filters)
        assert c.total == live.height
        assert {report.sample_rows[i]["id"] for i in c.sample_indices} == pool_ids.intersection(
            live["id"]
        )
    EvaluationReport.model_validate_json(report.model_dump_json())


def test_projection_uses_aligned_join_and_normalized_values() -> None:
    base = pl.DataFrame(
        {
            "id": ["c", "b", "a", "d"],
            "y": [1, 0, 1, 0],
            "score": ["one", "two", "three", "four"],
            "time": [date(2024, 1, 2)] * 4,
            "x": [None, np.nan, float("inf"), -float("inf")],
        }
    )
    pred = pl.DataFrame({"id": ["a", "b", "c", "d"], "score": [0.1, 0.2, 0.3, 0.4]})
    ctx = prepare_context(
        load_dataset(
            base=base, model_files={"M": (pred, "score")}, y_true="y", id_col="id", time_col="time"
        ),
        EvalConfig(max_sample_rows=4),
    )
    source = analyze_context(ctx, inference=False, include_slices=False)
    report = project(source, ctx, filters=[SearchFilter(text="none", columns=("id",))])
    assert report.cohorts[0].total == 0 and not report.cohorts[0].sample_indices
    assert {r["id"]: r["M"] for r in report.sample_rows} == {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    assert all(r["x"] is None and r["time"] == "2024-01-02" for r in report.sample_rows)
    json.dumps(report.model_dump(), allow_nan=False)


@pytest.mark.parametrize("settings", [EvalConfig(max_sample_rows=0), EvalConfig(no_samples=True)])
def test_private_chips_rules_and_distributions_preserve_original_aggregates(
    settings: EvalConfig,
) -> None:
    n = 120
    secret = "SECRET_individual_2fe3a004"
    ids = [f"record-{i}" for i in range(n)]
    ids[4] = secret
    region = ["west" if i % 4 else "north" for i in range(n)]
    region[4] = secret
    frame = pl.DataFrame(
        {
            "id": ids,
            "region": region,
            "private_feature": ["PRIVATE_CONSTANT"] * n,
            "y": np.arange(n) % 2,
            "A": np.linspace(0, 1, n),
            "B": np.linspace(1, 0, n),
        }
    )
    ds = load_dataset(frame, y_true="y", models={"a": "A", "b": "B"}, id_col="id")
    ctx = prepare_context(ds)
    source = analyze_context(ctx, inference=False, include_slices=False)
    split = partition(ds.y, ds.groups, settings.seed)
    safe = PredicateCondition(column="region", operator="eq", value="west")
    unsafe = PredicateCondition(column="region", operator="is_null_or_in", values=("west", secret))
    rules = tuple(
        SliceResult(
            model="a",
            lens="overall_error",
            partition_seed=settings.seed,
            partition_id=split.identity,
            predicate=rule,
            discovery_support=30,
            verification_support=37,
            family_size=2,
            status="verified",
            q_value=0.001,
            label=label,
        )
        for rule, label in ((safe, "region is west"), (unsafe, f"region includes {secret}"))
    )
    run = SliceRun(
        model="a",
        lens="overall_error",
        partition_id=split.identity,
        seed=settings.seed,
        results=rules,
        settings=settings,
    )
    source = source.model_copy(update={"slice_runs": (run,), "slices": rules})
    state = SnapshotState(filter=unsafe, active_view="explorer", sort_by="id", descending=True)
    chips = [SearchFilter(text=secret, columns=("id",))]
    hidden = project(source, prepare_context(ds, settings), filters=chips, state=state)
    assert hidden.privacy.redacted and hidden.sample_rows == ()
    assert hidden.captured_state.matched == hidden.cohorts[0].total == 1
    assert hidden.captured_state.filter is None and hidden.captured_state.filters == (
        RedactedFilter(),
    )
    assert hidden.cohorts[0].filters == hidden.captured_state.filters
    for d in hidden.cohorts[0].distributions:
        assert sum(b["selected"] for b in d["bins"]) == 1
    assert all(
        not c.polars_code and not c.pandas_code and not c.sample_indices for c in hidden.cohorts
    )
    assert hidden.comparisons[0].score_bins and not hidden.comparisons[0].scatter
    assert hidden.slices[0].predicate == safe and hidden.slices[0].label == "region is west"
    assert hidden.slices[1].predicate is None and hidden.slices[1].predicate_redacted
    assert hidden.slice_runs[0].results == hidden.slices
    assert all(r.status == "verified" and r.q_value == 0.001 for r in hidden.slices)
    raw = hidden.model_dump_json()
    assert secret not in raw and "PRIVATE_CONSTANT" not in raw
    EvaluationReport.model_validate_json(raw)


def test_slice_cohorts_limit_members_to_eligible_partition() -> None:
    n = 240
    frame = pl.DataFrame(
        {"y": np.arange(n) % 2, "M": np.tile([0.1, 0.4, 0.9], n // 3), "x": np.arange(n) % 5}
    )
    ctx = prepare_context(
        load_dataset(frame, y_true="y", models={"M": "M"}), EvalConfig(max_sample_rows=24)
    )
    r = analyze_context(ctx, include_slices=False, inference=False)
    split = partition(ctx.dataset.y, None, 42)
    pred = PredicateCondition(column="x", operator="ge", value=2, numeric=True)
    member = (frame["x"].to_numpy() >= 2) & ctx.dataset.y
    sample = SliceResult(
        model="M",
        lens="fnr",
        partition_seed=42,
        partition_id=split.identity,
        predicate=pred,
        discovery_support=int((member & split.discovery).sum()),
        verification_support=int((member & split.verification).sum()),
        status="exploratory",
        family_size=1,
    )
    report = project(r.model_copy(update={"slices": (sample,)}), ctx)
    for side, mask in (("all", member), ("verification", member & split.verification)):
        chip = SliceFilter(predicate=pred, lens="fnr", population=side, seed=42)
        cohort = next(c for c in report.cohorts if c.filters == (chip,))
        assert cohort.total == mask.sum()
        assert set(cohort.sample_indices) == {
            i for i, row in enumerate(report.sample_rows) if mask[row["row_ordinal"]]
        }
