"""Version pinning, bounded caches, and deterministic concurrency for E6."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event

import polars as pl
import pytest

from evalscope import EvalConfig
from evalscope.config import Costs
from evalscope.loader import AlignedDataset, load_dataset
from evalscope.metrics.thresholds import default_point
from evalscope.server import session as session_module
from evalscope.server.session import DatasetChanged, DatasetSession


@pytest.fixture
def dataset(six_row_oracle: pl.DataFrame) -> AlignedDataset:
    return load_dataset(six_row_oracle, y_true="y", models={"A": "A", "B": "B"}, id_col="id")


def test_atomic_replacement_rejects_invalid_settings_and_invalidates_version(
    dataset: AlignedDataset,
) -> None:
    session = DatasetSession()
    assert session.current is None
    with pytest.raises(DatasetChanged, match="Refresh"):
        session.pin(None)

    first = session.replace(dataset)
    assert session.current is first and session.pin(first.version) is first
    first_marker = first.cached("overview", "full", object)
    with pytest.raises(ValueError, match="undeclared|declared"):
        session.replace(dataset, EvalConfig(active_model="not-loaded"))
    assert session.pin(first.version) is first
    assert first.cached("overview", "full", object) is first_marker

    second = session.replace(dataset)
    assert second.version != first.version and session.current is second
    assert second.cached("overview", "full", object) is not first_marker
    with pytest.raises(DatasetChanged, match="Refresh"):
        session.pin(first.version)
    with pytest.raises(DatasetChanged, match="Refresh"):
        session.ensure_current(first)
    session.ensure_current(second)
    # Already-held readers still have a coherent version-specific dataset/cache.
    assert first.dataset.frame["id"].to_list() == ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert first.cached("overview", "full", object) is first_marker


def test_context_cache_normalizes_point_mapping_but_separates_semantic_changes(
    dataset: AlignedDataset,
) -> None:
    session = DatasetSession(dataset)
    view = session.current
    assert view is not None
    a = default_point("A", "prob", 0.50, Costs())
    b = default_point("B", "prob", 0.50, Costs())
    points = {"A": a, "B": b}
    first = view.context(points=points)
    assert view.context(points={"B": b, "A": a}) is first

    changed_config = EvalConfig(seed=9, calibration_bins=5)
    with_seed = view.context(changed_config, points)
    assert with_seed is not first and with_seed.config.seed == 9
    assert with_seed.prepared["A"] is first.prepared["A"]
    tuned = a.model_copy(update={"threshold": 0.6})
    with_threshold = view.context(points=points | {"A": tuned})
    assert with_threshold is not first
    assert with_threshold.prepared["A"] is first.prepared["A"]
    assert with_threshold.masks["A"].sum() == first.masks["A"].sum()
    more_strict = a.model_copy(update={"threshold": 0.85})
    assert view.context(points=points | {"A": more_strict}).masks["A"].sum() == 1
    expensive = a.model_copy(update={"costs": Costs(fn=9)})
    with_costs = view.context(points=points | {"A": expensive})
    assert with_costs is not first and with_costs.points["A"].costs.fn == 9
    assert view.context(points=points) is first


@pytest.mark.parametrize("fail", [False, True])
def test_identical_inflight_work_is_shared_and_failure_can_be_retried(
    dataset: AlignedDataset,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    entered, waiter_entered, release = Event(), Event(), Event()
    result = object()

    class ObservedFuture(Future):
        def result(self, timeout: float | None = None) -> object:
            waiter_entered.set()
            return super().result(timeout)

    monkeypatch.setattr(session_module, "Future", ObservedFuture)
    view = DatasetSession(dataset).current
    assert view is not None

    def owner() -> object:
        entered.set()
        assert release.wait(5), "test did not release cache owner"
        if fail:
            raise RuntimeError("synthetic calculation failure")
        return result

    def duplicate() -> object:
        pytest.fail("duplicate calculation ran concurrently")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(view.cached, "overview", ("A", 0.5), owner)
        try:
            assert entered.wait(5), "owner did not start"
            waiter = pool.submit(view.cached, "overview", ("A", 0.5), duplicate)
            assert waiter_entered.wait(5), "identical work did not join the live calculation"
        finally:
            release.set()
        if fail:
            for task in (first, waiter):
                with pytest.raises(RuntimeError, match="synthetic calculation failure"):
                    task.result(timeout=5)
        else:
            assert first.result(timeout=5) is waiter.result(timeout=5) is result

    # The failure entry is removed, and a fresh success is subsequently stable.
    assert view.cached("overview", ("A", 0.5), lambda: result) is result
    assert view.cached("overview", ("A", 0.5), duplicate) is result


def test_distinct_keys_compute_concurrently_and_namespaces_do_not_alias(
    dataset: AlignedDataset,
) -> None:
    view = DatasetSession(dataset).current
    assert view is not None
    simultaneous = Barrier(2)

    def calculate(value: str) -> str:
        simultaneous.wait(timeout=5)
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(view.cached, "overview", ("A", 0.5), lambda: calculate("half"))
        b = pool.submit(view.cached, "overview", ("A", 0.75), lambda: calculate("strict"))
        assert a.result(timeout=5) == "half" and b.result(timeout=5) == "strict"
    assert view.cached("rows", ("A", 0.5), lambda: "page") == "page"
    assert view.cached("overview", ("A", 0.5), lambda: "wrong") == "half"


def test_cache_lru_and_byte_budget_are_bounded(dataset: AlignedDataset) -> None:
    view = DatasetSession(dataset, max_entries=2).current
    assert view is not None
    a = view.cached("rows", "a", object)
    b = view.cached("rows", "b", object)
    assert view.cached("rows", "a", object) is a
    view.cached("rows", "c", object)
    assert view.cached("rows", "a", object) is a
    assert view.cached("rows", "b", object) is not b

    small = DatasetSession(dataset, max_bytes=256).current
    assert small is not None
    large = small.cached("exports", "large", lambda: bytes(1024))
    assert small.cached("exports", "large", lambda: bytes(1024)) is not large
    expected = small.cached("exports", "small", lambda: bytes(20))
    assert small.cached("exports", "small", lambda: bytes(20)) is expected
