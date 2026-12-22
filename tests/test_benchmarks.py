"""Scale and full-report benchmarks for release qualification."""

from __future__ import annotations

import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from evalscope import EvalConfig, evaluate
from evalscope.evaluation import analyze_context, prepare_context
from evalscope.export.projection import project
from evalscope.export.snapshot import write_html
from evalscope.loader import load_dataset
from evalscope.metrics.bootstrap import bootstrap_metrics
from evalscope.metrics.comparison import compare_pair, sample_indices
from evalscope.metrics.slice_discovery import partition
from evalscope.metrics.slices import run_slices
from evalscope.models import DisagreementFilter, FeatureFilter, PredicateCondition
from evalscope.server import explorer
from evalscope.server.app import create_app
from evalscope.server.session import DatasetSession


def _synthetic_scale_frame(rows: int, *, groups: int = 4_000, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    z = rng.normal(size=rows)
    logit = -0.8 + 1.4 * x + 0.9 * z
    prob_true = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(rows) < prob_true).astype(np.uint8)
    score_a = 1.0 / (1.0 + np.exp(-(-0.8 + 1.2 * x + 0.35 * rng.normal(size=rows))))
    score_b = 1.0 / (1.0 + np.exp(-(-0.8 + 1.4 * x + 0.9 * z + 0.25 * rng.normal(size=rows))))
    return pl.DataFrame(
        {
            "row_id": [f"id-{i:07d}" for i in range(rows)],
            "entity_id": [f"g-{i:05d}" for i in rng.integers(groups, size=rows)],
            "y": y,
            "model_a": score_a,
            "model_b": score_b,
            "region": rng.choice(["north", "south", "east", "west"], size=rows),
            "channel": rng.choice(["web", "branch", "partner"], size=rows),
            "tenure_months": rng.integers(0, 60, size=rows),
            "amount": np.round(rng.lognormal(9.0, 0.7, size=rows), 2),
        }
    )


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return rss / divisor


def test_200k_interactive_filtered_page_latency() -> None:
    frame = _synthetic_scale_frame(200_000)
    dataset = load_dataset(
        frame,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="row_id",
        group_col="entity_id",
    )
    context = prepare_context(dataset, EvalConfig(seed=42))
    filters = [
        DisagreementFilter(a="A", b="B", quadrant="only_a_right"),
        FeatureFilter(predicate=PredicateCondition(column="region", operator="eq", value="west")),
    ]

    # Warm-up one small slice so lazy Polars/NumPy caches are initialized cleanly, then measure.
    t0 = perf_counter()
    polars_result = explorer.query_rows(
        context,
        filters,
        model="B",
        pair=("A", "B"),
        page=1,
        page_size=50,
        sort_by="model_b",
        descending=True,
    )
    polars_ms = (perf_counter() - t0) * 1000.0

    app = create_app(DatasetSession(dataset, EvalConfig(seed=42)), token="bench-token")
    with TestClient(app, base_url="http://127.0.0.1:8421") as client:
        state = client.get("/api/state").json()
        version = state["dataset_version"]
        payload = {
            "dataset_version": version,
            "filters": [f.model_dump() for f in filters],
            "model": "B",
            "pair": ["A", "B"],
            "page": 1,
            "page_size": 50,
            "sort_by": "model_b",
            "descending": True,
        }
        t1 = perf_counter()
        cold_resp = client.post("/api/rows", json=payload)
        cold_http_ms = (perf_counter() - t1) * 1000.0
        assert cold_resp.status_code == 200

        t2 = perf_counter()
        warm_resp = client.post("/api/rows", json=payload)
        warm_http_ms = (perf_counter() - t2) * 1000.0
        assert warm_resp.status_code == 200

    body = cold_resp.json()
    assert body["total"] == polars_result.total
    assert body["total"] > 0
    assert len(body["rows"]) <= 50
    assert len(body["distributions"]) == len(dataset.features)
    print(
        f"\n[BENCH 200k /api/rows] polars={polars_ms:.1f}ms "
        f"http_cold={cold_http_ms:.1f}ms http_warm={warm_http_ms:.1f}ms "
        f"matched={polars_result.total}"
    )
    if os.getenv("EVALSCOPE_STRICT_BENCHMARKS") == "1":
        assert polars_ms < 150.0
        assert cold_http_ms < 150.0


def test_200k_full_report_phases_cold_and_warm(tmp_path: Path) -> None:
    frame = _synthetic_scale_frame(200_000)
    cfg = EvalConfig(seed=42, bootstrap_rounds=500)

    t0 = perf_counter()
    dataset = load_dataset(
        frame,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="row_id",
        group_col="entity_id",
    )
    context = prepare_context(dataset, cfg)
    t_load = perf_counter() - t0

    t1 = perf_counter()
    draws = bootstrap_metrics(context)
    t_bootstrap = perf_counter() - t1

    t2 = perf_counter()
    report_no_slices = analyze_context(context, inference=False, include_slices=False)
    t_metrics_only = perf_counter() - t2

    t3 = perf_counter()
    y = dataset.y
    correctness = {name: y == context.masks[name] for name in dataset.metadata.model_names}
    scatter_indices = sample_indices(len(y), cfg.effective_sample_cap, cfg.seed)
    repeated_clusters = dataset.groups is not None and int(np.max(dataset.groups)) + 1 < len(y)
    pair_result = compare_pair(
        context,
        report_no_slices.leaderboard,
        correctness,
        "A",
        "B",
        draws=draws,
        method="cluster",
        scatter_indices=scatter_indices,
        clustered=repeated_clusters,
    )
    t_pair = perf_counter() - t3
    assert pair_result.quadrants is not None

    t4 = perf_counter()
    assignment = partition(y, dataset.groups, cfg.seed)
    slice_run = run_slices(context, assignment=assignment)
    reg_run = run_slices(context, lens="model_b_regression", assignment=assignment)
    t_slices = perf_counter() - t4
    assert slice_run.family_size >= 1 and reg_run.family_size >= 1

    t5 = perf_counter()
    cold_report = evaluate(
        frame,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="row_id",
        group_col="entity_id",
        config=cfg,
    )
    html_out = tmp_path / "bench-200k.html"
    json_out = tmp_path / "bench-200k.json"
    md_out = tmp_path / "bench-200k.md"
    t_inj_start = perf_counter()
    write_html(cold_report, html_out)
    cold_report.to_json(json_out)
    md_out.write_text(cold_report.to_markdown(), encoding="utf-8")
    t_inject = perf_counter() - t_inj_start
    t_cold_total = perf_counter() - t5

    assert html_out.is_file() and json_out.is_file() and md_out.is_file()

    # Warm cached path through the Live server
    app = create_app(DatasetSession(dataset, cfg), token="bench-token")
    with TestClient(app, base_url="http://127.0.0.1:8421") as client:
        version = client.get("/api/state").json()["dataset_version"]
        req = {"dataset_version": version}
        assert client.post("/api/overview", json=req).status_code == 200
        assert client.post("/api/compare", json=req).status_code == 200
        assert client.post("/api/slices", json=req).status_code == 200
        assert (
            client.post(
                "/api/export/snapshot",
                json={"dataset_version": version, "format": "html"},
                headers={"X-EvalScope-Token": "bench-token"},
            ).status_code
            == 200
        )

        t_warm_start = perf_counter()
        assert client.post("/api/overview", json=req).status_code == 200
        assert client.post("/api/compare", json=req).status_code == 200
        assert client.post("/api/slices", json=req).status_code == 200
        snap = client.post(
            "/api/export/snapshot",
            json={"dataset_version": version, "format": "html"},
            headers={"X-EvalScope-Token": "bench-token"},
        )
        assert snap.status_code == 200
        t_warm_total = perf_counter() - t_warm_start

    _ = project(cold_report, context)
    print(
        f"\n[BENCH 200k full report] cold_total={t_cold_total:.3f}s warm_total={t_warm_total:.3f}s "
        f"| load={t_load:.3f}s metrics_only={t_metrics_only:.3f}s bootstrap={t_bootstrap:.3f}s "
        f"pair={t_pair:.3f}s slices={t_slices:.3f}s bundle_export={t_inject:.3f}s "
        f"| cpus={os.cpu_count()} polars={pl.__version__} numpy={np.__version__}"
    )
    if os.getenv("EVALSCOPE_STRICT_BENCHMARKS") == "1":
        assert t_cold_total < 5.0


def test_500k_compound_filter_and_full_export(tmp_path: Path) -> None:
    rows = 520_000
    frame = _synthetic_scale_frame(rows, groups=10_000, seed=101)
    dataset = load_dataset(
        frame,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="row_id",
        group_col="entity_id",
    )
    context = prepare_context(dataset, EvalConfig(seed=101))
    filters = [
        DisagreementFilter(a="A", b="B", quadrant="only_a_right"),
        FeatureFilter(predicate=PredicateCondition(column="region", operator="eq", value="west")),
        FeatureFilter(
            predicate=PredicateCondition(column="tenure_months", operator="lt", value=12)
        ),
    ]

    t0 = perf_counter()
    filtered = explorer.filtered_frame(
        context,
        filters,
        model="B",
        pair=("A", "B"),
        sort_by="model_b",
        descending=True,
    )
    export_csv = tmp_path / "export-520k.csv"
    filtered.write_csv(export_csv)
    elapsed = perf_counter() - t0

    reloaded = pl.read_csv(export_csv)
    assert reloaded.height == filtered.height
    assert reloaded.height > 0
    assert reloaded["row_id"].n_unique() == filtered.height
    assert set(reloaded["region"].to_list()) == {"west"}
    assert reloaded["tenure_months"].max() < 12  # type: ignore[operator]
    rss_mb = _peak_rss_mb()
    print(
        f"\n[BENCH 520k export] rows={rows} matched={filtered.height} "
        f"filter+csv={elapsed:.3f}s peak_rss={rss_mb:.1f}MB"
    )
