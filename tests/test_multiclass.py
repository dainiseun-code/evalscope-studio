"""Tests for v2.0 multiclass classification, confusion drilldown, slices, CLI, and parity."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl
import pytest
from browser_support import chromium as chromium
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from evalscope import EvalConfig, evaluate
from evalscope.cli import app as cli_app
from evalscope.evaluation import analyze_dataset, prepare_context
from evalscope.loader import load_dataset
from evalscope.models import (
    DisagreementFilter,
    EvalSnapshot,
    EvaluationReport,
    MulticlassConfusionFilter,
    PredicateCondition,
    SliceFilter,
)
from evalscope.server.app import create_app
from evalscope.server.explorer import filtered_frame, query_rows

if TYPE_CHECKING:
    from playwright.sync_api import Browser

_FIXTURE_V1 = Path(__file__).parent / "fixtures" / "binary-snapshot-v1.json"


def _exec_polars(code: str, df: pl.DataFrame) -> pl.DataFrame:
    env: dict[str, object] = {"df": df}
    exec(code, env)
    out = env["result"]
    assert isinstance(out, pl.DataFrame)
    return out


def _exec_pandas(code: str, df: pd.DataFrame) -> pd.DataFrame:
    env: dict[str, object] = {"df": df}
    exec(code, env)
    out = env["result"]
    assert isinstance(out, pd.DataFrame)
    return out


def test_multiclass_oracle_ties_macros_top_k_and_missing_class() -> None:
    # Declared order is non-alphabetical: high (0), med (1), low (2).
    labels = ("high", "med", "low")
    # Row 0: tie 0.4/0.4/0.2 between high(0) and med(1) -> argmax=high(0), top2={high, med}
    # Row 1: 0.7/0.2/0.1 -> argmax=high(0), y="high" -> hit top-1 & top-2
    # Row 2: 0.1/0.6/0.3 -> argmax=med(1), top2={med, low}; y="low" -> wrong top-1, hit top-2
    # Row 3: 0.2/0.3/0.5 -> argmax=low(2), top2={low, med}; y="high" -> wrong top-1 & wrong top-2
    # Row 4: 0.2/0.2/0.6 -> argmax=low(2), y="low" -> hit top-1 & top-2
    # Row 5: 0.1/0.8/0.1 -> argmax=med(1), y="med" -> hit top-1 & top-2
    df = pl.DataFrame(
        {
            "id": ["r0", "r1", "r2", "r3", "r4", "r5"],
            "y": ["med", "high", "low", "high", "low", "med"],
            "p_high": [0.40, 0.70, 0.10, 0.20, 0.20, 0.10],
            "p_med": [0.40, 0.20, 0.60, 0.30, 0.20, 0.80],
            "p_low": [0.20, 0.10, 0.30, 0.50, 0.60, 0.10],
            # hard model never predicts "low" (zero predicted denominator for class "low")
            "hard": ["high", "high", "med", "med", "med", "med"],
        }
    )
    report = evaluate(
        df,
        y_true="y",
        models={"prob": ("p_high", "p_med", "p_low"), "hard": "hard:hard"},
        id_col="id",
        class_labels=labels,
        task="multiclass",
        config=EvalConfig(task="multiclass", bootstrap_rounds=60),
        include_slices=False,
    )
    assert report.schema_version == "2.0"
    assert report.metadata.task == "multiclass"
    assert report.metadata.class_labels == labels
    assert "p_high" not in report.metadata.effective_features

    # Check exact 3x3 confusion matrix for prob (rows=true, cols=pred)
    # y=high (r1->high, r3->low): [1, 0, 1]
    # y=med  (r0->high [tie breaks to lowest index high!], r5->med): [1, 1, 0]
    # y=low  (r2->med, r4->low): [0, 1, 1]
    mc_prob = report.multiclass_confusions["prob"]
    assert mc_prob.labels == labels
    assert mc_prob.counts == ((1, 0, 1), (1, 1, 0), (0, 1, 1))

    lb_prob = report.leaderboard["prob"]
    assert lb_prob["accuracy"].value == pytest.approx(3 / 6)
    assert lb_prob["top_1_class_accuracy"].value == pytest.approx(3 / 6)
    assert lb_prob["top_2_class_accuracy"].value == pytest.approx(5 / 6)
    assert lb_prob["top_3_class_accuracy"].value == pytest.approx(1.0)
    assert lb_prob["micro_f1"].value == pytest.approx(3 / 6)
    # All 3 classes have prec=0.5, rec=0.5, f1=0.5 -> macro_f1 == 0.5
    assert lb_prob["macro_precision"].value == pytest.approx(0.5)
    assert lb_prob["macro_recall"].value == pytest.approx(0.5)
    assert lb_prob["macro_f1"].value == pytest.approx(0.5)

    # Exact manual log_loss and multiclass Brier
    true_probs = [0.4, 0.7, 0.3, 0.2, 0.6, 0.8]
    expected_ll = sum(-math.log(p) for p in true_probs) / 6.0
    rows_p = [
        [0.4, 0.4, 0.2],
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3],
        [0.2, 0.3, 0.5],
        [0.2, 0.2, 0.6],
        [0.1, 0.8, 0.1],
    ]
    rows_y = [1, 0, 2, 0, 2, 1]
    expected_brier = (
        sum(
            sum((p_row[k] - (1.0 if k == yi else 0.0)) ** 2 for k in range(3))
            for p_row, yi in zip(rows_p, rows_y, strict=True)
        )
        / 6.0
    )
    assert lb_prob["log_loss"].value == pytest.approx(expected_ll)
    assert lb_prob["brier"].value == pytest.approx(expected_brier)

    # Hard model: "low" never predicted -> zero denominator excluded from macro_precision
    lb_hard = report.leaderboard["hard"]
    assert lb_hard["top_2_class_accuracy"].value is None
    assert lb_hard["log_loss"].value is None
    assert lb_hard["macro_precision"].value is not None
    assert lb_hard["macro_precision"].reason is not None
    assert "low" in lb_hard["macro_precision"].reason
    low_ovr = next(item for item in report.per_class["hard"] if item.label == "low")
    assert low_ovr.metrics["precision"].value is None
    assert low_ovr.metrics["precision"].denominator == 0
    assert low_ovr.metrics["precision"].reason is not None


def test_multiclass_validation_and_row_sum_tolerance() -> None:
    bad_sum = pl.DataFrame(
        {"y": ["a", "b"], "pa": [0.5, 0.3], "pb": [0.5, 0.3], "pc": [0.0005, 0.4]}
    )
    with pytest.raises(ValueError, match="summing outside"):
        load_dataset(
            bad_sum,
            y_true="y",
            models={"m": ("pa", "pb", "pc")},
            class_labels=("a", "b", "c"),
            task="multiclass",
        )
    within_tol = pl.DataFrame(
        {"y": ["a", "b"], "pa": [0.5, 0.3], "pb": [0.5, 0.3], "pc": [0.00005, 0.4]}
    )
    ds = load_dataset(
        within_tol,
        y_true="y",
        models={"m": ("pa", "pb", "pc")},
        class_labels=("a", "b", "c"),
        task="multiclass",
    )
    assert ds.y_int is not None
    assert list(ds.y_int) == [0, 1]

    with pytest.raises(ValueError, match="class_labels"):
        load_dataset(within_tol, y_true="y", models={"m": ("pa", "pb", "pc")}, task="multiclass")


def test_multiclass_filters_csv_and_codegen_parity(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "id": ["id0", "id1", "id2", "id3", "id4", "id5"],
            "y": ["c2", "c0", "c1", "c0", "c2", "c1"],
            "p0_a": [0.6, 0.8, 0.2, 0.1, 0.1, 0.4],
            "p1_a": [0.2, 0.1, 0.7, 0.6, 0.2, 0.4],
            "p2_a": [0.2, 0.1, 0.1, 0.3, 0.7, 0.2],
            "pred_b": ["c0", "c0", "c1", "c0", "c2", "c2"],
            "band": ["west", "east", "west", "east", "west", "east"],
        }
    )
    # Joined files test: A and B come from separate tables
    b_path = tmp_path / "b.parquet"
    df.select("id", pl.col("pred_b").alias("pred")).write_parquet(b_path)
    base = df.drop("p0_a", "p1_a", "p2_a", "pred_b")

    ds = load_dataset(
        base=base,
        model_files={
            "A": (df.select("id", "p0_a", "p1_a", "p2_a"), ("p0_a", "p1_a", "p2_a")),
            "B": (b_path, "pred:hard"),
        },
        y_true="y",
        id_col="id",
        class_labels=("c0", "c1", "c2"),
        task="multiclass",
    )
    ctx = prepare_context(ds, EvalConfig(task="multiclass"))
    # True c1, pred c0 -> tie at id5 (0.4, 0.4, 0.2) resolves to c0!
    f_cell = [MulticlassConfusionFilter(model="A", true_class="c1", predicted_class="c0")]
    res = query_rows(ctx, f_cell)
    assert res.total == 1
    assert [row["id"] for row in res.rows] == ["id5"]

    aligned_pl = df.with_columns(pl.col("pred_b").alias("pred"))
    aligned_pd = aligned_pl.to_pandas()
    pl_out = _exec_polars(res.polars_code, aligned_pl)
    pd_out = _exec_pandas(res.pandas_code, aligned_pd)
    assert pl_out["id"].to_list() == ["id5"]
    assert pd_out["id"].tolist() == ["id5"]

    # Disagreement filter across A and B
    res_dis = query_rows(ctx, [DisagreementFilter(a="A", b="B", quadrant="only_b_right")])
    # id3: A predicted c1 (wrong), B predicted c0 (right) -> only_b_right
    assert [row["id"] for row in res_dis.rows] == ["id3"]
    assert _exec_polars(res_dis.polars_code, aligned_pl)["id"].to_list() == ["id3"]
    assert _exec_pandas(res_dis.pandas_code, aligned_pd)["id"].tolist() == ["id3"]

    # Export filtered frame matches
    csv_out = filtered_frame(ctx, f_cell)
    assert csv_out["id"].to_list() == ["id5"]


def test_multiclass_weights_bootstrap_and_class_error_slices() -> None:
    rng = np.random.default_rng(77)
    n = 360
    region = np.where(np.arange(n) % 2 == 0, "west", "east")
    labels = ("alpha", "beta", "gamma")
    y = np.array([labels[i % 3] for i in range(n)])
    probs = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ci = i % 3
        probs[i, ci] = 0.75
        probs[i, (ci + 1) % 3] = 0.15
        probs[i, (ci + 2) % 3] = 0.10
        # Inject errors specifically for class "beta" in "west"
        if y[i] == "beta" and region[i] == "west" and rng.random() < 0.85:
            probs[i] = [0.6, 0.25, 0.15]
    w = np.where(region == "west", 2.0, 1.0)
    df = pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "y": y,
            "pa": probs[:, 0],
            "pb": probs[:, 1],
            "pc": probs[:, 2],
            "region": region,
            "w": w,
        }
    )
    cfg = EvalConfig(
        task="multiclass",
        bootstrap_rounds=80,
        inference_rounds=499,
        min_slice_support=20,
        slice_lens="class_error",
        target_class="beta",
    )
    ds = load_dataset(
        df,
        y_true="y",
        models={"m": ("pa", "pb", "pc")},
        id_col="id",
        weight_col="w",
        class_labels=labels,
        task="multiclass",
    )
    report = analyze_dataset(ds, config=cfg)
    assert report.schema_version == "2.0"
    assert report.leaderboard["m"]["accuracy"].interval is not None
    assert report.leaderboard["m"]["accuracy"].weighted_support == pytest.approx(float(np.sum(w)))
    run = report.slice_runs[0]
    assert run.lens == "class_error"
    assert run.target_class == "beta"
    verified = [s for s in run.results if s.status == "verified"]
    assert verified, "Expected verified slice for beta errors in west"

    ctx = prepare_context(ds, cfg)
    slice_flt = SliceFilter(
        predicate=PredicateCondition(column="region", operator="eq", value="west"),
        population="verification",
        lens="class_error",
        seed=cfg.seed,
        target_class="beta",
    )
    q = query_rows(ctx, [slice_flt])
    assert q.total > 0
    assert all(r["y"] == "beta" and r["region"] == "west" for r in q.rows)


def test_multiclass_cli_browser_drilldown_and_backward_compat(
    chromium: Browser, tmp_path: Path
) -> None:
    df = pl.DataFrame(
        {
            "id": ["id0", "id1", "id2", "id3", "id4", "id5"],
            "y": ["low", "med", "high", "low", "med", "high"],
            "p_low": [0.8, 0.5, 0.1, 0.7, 0.1, 0.2],
            "p_med": [0.1, 0.3, 0.2, 0.2, 0.7, 0.2],
            "p_high": [0.1, 0.2, 0.7, 0.1, 0.2, 0.6],
            "hard": ["low", "med", "high", "low", "med", "high"],
        }
    )
    csv_path = tmp_path / "mc.csv"
    df.write_csv(csv_path)
    html_out = tmp_path / "mc.html"
    json_out = tmp_path / "mc.json"
    md_out = tmp_path / "mc.md"

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "report",
            str(csv_path),
            "--task",
            "multiclass",
            "--y-true",
            "y",
            "--id-col",
            "id",
            "--class-label",
            "low,med,high",
            "--model",
            "prob=p_low,p_med,p_high",
            "--model",
            "hard=hard:hard",
            "--html",
            str(html_out),
            "--json",
            str(json_out),
            "--markdown",
            str(md_out),
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = EvaluationReport.model_validate_json(json_out.read_text(encoding="utf-8"))
    assert parsed.schema_version == "2.0"
    md_text = md_out.read_text(encoding="utf-8")
    assert "Multiclass confusion matrices" in md_text
    assert "Per-class OvR metrics" in md_text

    # Live API check
    app = create_app(port=8422, token="mc-tok")
    with TestClient(app, base_url="http://127.0.0.1:8422") as client:
        loaded = client.post(
            "/api/dataset/load",
            json={
                "path": str(csv_path),
                "task": "multiclass",
                "y_true": "y",
                "class_labels": ["low", "med", "high"],
                "models": {"prob": ["p_low", "p_med", "p_high"], "hard": "hard:hard"},
                "id_col": "id",
            },
            headers={"X-EvalScope-Token": "mc-tok"},
        )
        assert loaded.status_code == 200, loaded.text
        ver = loaded.json()["dataset_version"]
        ov = client.post("/api/overview", json={"dataset_version": ver})
        assert ov.status_code == 200
        cal = client.post("/api/calibration", json={"dataset_version": ver})
        assert cal.status_code == 200 and cal.json()["multiclass_calibration"] is not None

        # CSV export for cell true="med", predicted="low" (id1)
        exp = client.post(
            "/api/export/rows",
            json={
                "dataset_version": ver,
                "filters": [
                    {
                        "kind": "multiclass_confusion",
                        "model": "prob",
                        "true_class": "med",
                        "predicted_class": "low",
                    }
                ],
                "format": "csv",
            },
            headers={"X-EvalScope-Token": "mc-tok"},
        )
        assert exp.status_code == 200
        rows_csv = list(csv.DictReader(exp.text.splitlines()))
        assert [r["id"] for r in rows_csv] == ["id1"]

    # Offline Playwright file:// test: click KxK confusion cell and inspect filtered Explorer table
    ctx = chromium.new_context(offline=True)
    ctx.set_default_timeout(8_000)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(html_out.as_uri())
        page.get_by_text("Confusion matrices").wait_for()
        cell_btn = page.get_by_role("button", name="prob: true med, predicted low, 1 rows")
        cell_btn.click()
        page.get_by_text("1 matching population rows").wait_for()
        assert page.get_by_text("prob: true med → pred low").is_visible()
        assert page.get_by_role("cell", name="id1").is_visible()
        assert not errors
    finally:
        ctx.close()

    # Backward compatibility: v1.0 fixture and binary report keep schema_version "1.0"
    v1_snap = EvalSnapshot.model_validate_json(_FIXTURE_V1.read_text(encoding="utf-8"))
    assert v1_snap.schema_version == "1.0"
    bin_rep = evaluate(
        pl.DataFrame({"y": [0, 1], "s": [0.2, 0.8]}),
        y_true="y",
        models={"m": "s"},
        include_slices=False,
    )
    assert bin_rep.schema_version == "1.0"
