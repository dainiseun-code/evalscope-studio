"""E10 gate: regression task, sample-weighted estimands, and v1.0 backward compatibility."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest
from browser_support import chromium as chromium
from fastapi.testclient import TestClient

from evalscope import EvalConfig, EvaluationReport, evaluate
from evalscope.models import EvalSnapshot
from evalscope.server.app import create_app

if TYPE_CHECKING:
    from playwright.sync_api import Browser

_FIXTURE_V1 = Path(__file__).parent / "fixtures" / "binary-snapshot-v1.json"


def test_hand_checked_weighted_regression_oracle() -> None:
    # truth = [10, 10], pred = [9, 12] -> residuals (pred - truth) = [-1, +2]
    # weights = [1, 3] -> MAE = (1*1 + 3*2)/4 = 7/4, RMSE = sqrt((1*1 + 3*4)/4) = sqrt(13/4)
    frame = pl.DataFrame(
        {
            "id": ["a", "b"],
            "y": [10.0, 10.0],
            "pred": [9.0, 12.0],
            "w": [1.0, 3.0],
        }
    )
    report = evaluate(
        frame,
        y_true="y",
        models={"m": "pred"},
        id_col="id",
        weight_col="w",
        task="regression",
        inference=False,
        include_slices=False,
    )
    assert report.schema_version == "1.1"
    assert report.metadata.task == "regression"
    assert report.metadata.weight_col == "w"
    assert report.metadata.effective_features == ()
    assert report.confusions == {}
    metrics = report.leaderboard["m"]
    assert metrics["mae"].value == pytest.approx(7.0 / 4.0)
    assert metrics["rmse"].value == pytest.approx(math.sqrt(13.0 / 4.0))
    assert metrics["bias"].value == pytest.approx(5.0 / 4.0)
    assert metrics["median_abs_error"].value == pytest.approx(2.0)
    assert metrics["r2"].value is None
    assert metrics["r2"].reason == "Zero truth variance."
    assert metrics["mae"].support == 2
    assert metrics["mae"].weighted_support == pytest.approx(4.0)


def test_unit_weights_reproduce_binary_v1_outputs(six_row_oracle: pl.DataFrame) -> None:
    weighted_df = six_row_oracle.with_columns(pl.lit(1.0).alias("w"))
    cfg = EvalConfig(seed=42, bootstrap_rounds=100, min_slice_support=2)
    base = evaluate(
        six_row_oracle,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        config=cfg,
        include_slices=False,
    )
    unit = evaluate(
        weighted_df,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        weight_col="w",
        config=cfg,
        include_slices=False,
    )
    assert base.schema_version == "1.0"
    assert unit.schema_version == "1.1"
    assert unit.metadata.effective_features == ()
    for m in ("A", "B"):
        assert unit.confusions[m] == base.confusions[m]
        for k, est in base.leaderboard[m].items():
            u_est = unit.leaderboard[m][k]
            assert u_est.value == pytest.approx(est.value)
            if est.interval is not None and u_est.interval is not None:
                assert u_est.interval.lower == pytest.approx(est.interval.lower)
                assert u_est.interval.upper == pytest.approx(est.interval.upper)
        for strat in ("uniform", "quantile"):
            assert unit.calibration[m][strat].ece == pytest.approx(base.calibration[m][strat].ece)
            assert unit.calibration[m][strat].mce == pytest.approx(base.calibration[m][strat].mce)


def test_positive_weight_scaling_invariance() -> None:
    rng = np.random.default_rng(123)
    n = 300
    x = rng.normal(size=n)
    y_bin = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(np.uint8)
    w = rng.uniform(0.2, 4.5, size=n)
    scale = 3.75

    bin_df = pl.DataFrame(
        {
            "id": [f"r-{i}" for i in range(n)],
            "grp": [f"g-{i // 3}" for i in range(n)],
            "y": y_bin,
            "p1": 1 / (1 + np.exp(-(0.8 * x))),
            "p2": 1 / (1 + np.exp(-(1.1 * x))),
            "feat": x,
            "w1": w,
            "w2": w * scale,
        }
    )
    cfg_b = EvalConfig(
        seed=7, bootstrap_rounds=120, min_slice_support=30, min_verification_groups=10
    )
    r1 = evaluate(
        bin_df.drop("w2"),
        y_true="y",
        models={"M1": "p1", "M2": "p2"},
        id_col="id",
        group_col="grp",
        weight_col="w1",
        config=cfg_b,
    )
    r2 = evaluate(
        bin_df.drop("w1"),
        y_true="y",
        models={"M1": "p1", "M2": "p2"},
        id_col="id",
        group_col="grp",
        weight_col="w2",
        config=cfg_b,
    )
    for m in ("M1", "M2"):
        for k, e1 in r1.leaderboard[m].items():
            e2 = r2.leaderboard[m][k]
            assert e2.value == pytest.approx(e1.value)
            assert e2.weighted_support == pytest.approx((e1.weighted_support or 0.0) * scale)
            if e1.interval is not None and e2.interval is not None:
                assert e2.interval.lower == pytest.approx(e1.interval.lower)
                assert e2.interval.upper == pytest.approx(e1.interval.upper)
    for s1, s2 in zip(r1.slices, r2.slices, strict=True):
        assert s2.status == s1.status
        assert s2.q_value == pytest.approx(s1.q_value)
        if s1.lift is not None and s2.lift is not None:
            assert s2.lift.value == pytest.approx(s1.lift.value)

    # Also verify positive scale invariance for regression
    y_reg = 2.0 * x + rng.normal(scale=0.5, size=n)
    reg_df = pl.DataFrame(
        {
            "id": [f"r-{i}" for i in range(n)],
            "y": y_reg,
            "m1": 1.8 * x,
            "m2": 2.0 * x + 0.1,
            "feat": x,
            "w1": w,
            "w2": w * scale,
        }
    )
    cfg_r = EvalConfig(task="regression", seed=7, bootstrap_rounds=120)
    rr1 = evaluate(
        reg_df.drop("w2"),
        y_true="y",
        models={"M1": "m1", "M2": "m2"},
        id_col="id",
        weight_col="w1",
        task="regression",
        config=cfg_r,
        include_slices=False,
    )
    rr2 = evaluate(
        reg_df.drop("w1"),
        y_true="y",
        models={"M1": "m1", "M2": "m2"},
        id_col="id",
        weight_col="w2",
        task="regression",
        config=cfg_r,
        include_slices=False,
    )
    for k in ("mae", "rmse", "r2", "bias", "median_abs_error"):
        assert rr2.leaderboard["M1"][k].value == pytest.approx(rr1.leaderboard["M1"][k].value)
        if rr1.leaderboard["M1"][k].interval is not None:
            assert rr2.leaderboard["M1"][k].interval is not None
            assert rr2.leaderboard["M1"][k].interval.lower == pytest.approx(
                rr1.leaderboard["M1"][k].interval.lower
            )
            assert rr2.leaderboard["M1"][k].interval.upper == pytest.approx(
                rr1.leaderboard["M1"][k].interval.upper
            )


def test_weight_validation_rejects_invalid_inputs() -> None:
    base = pl.DataFrame({"y": [1.0, 2.0], "p": [1.1, 1.9], "w": [1.0, 1.0]})
    with pytest.raises(ValueError, match="negative"):
        evaluate(
            base.with_columns(pl.Series("w", [-0.1, 1.0])),
            y_true="y",
            models={"m": "p"},
            weight_col="w",
            task="regression",
        )
    with pytest.raises(ValueError, match="positive total"):
        evaluate(
            base.with_columns(pl.Series("w", [0.0, 0.0])),
            y_true="y",
            models={"m": "p"},
            weight_col="w",
            task="regression",
        )
    with pytest.raises(ValueError, match="null or non-finite"):
        evaluate(
            base.with_columns(pl.Series("w", [1.0, float("nan")])),
            y_true="y",
            models={"m": "p"},
            weight_col="w",
            task="regression",
        )
    with pytest.raises(ValueError, match="another role"):
        evaluate(base, y_true="y", models={"m": "p"}, weight_col="p", task="regression")


def test_regression_verified_slices_group_bootstrap_and_redaction(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    groups = 160
    per_group = 10
    n = groups * per_group
    g_ids = np.repeat(np.arange(groups), per_group)
    region = np.where((g_ids % 2) == 0, "west", "east")
    x = rng.normal(size=n)
    y = 10.0 + 3.0 * x + rng.normal(scale=0.3, size=n)
    # Plant a large error in region == 'west'
    pred_a = 10.0 + 3.0 * x
    pred_b = np.where(region == "west", pred_a + 4.0, pred_a)
    weights = np.where(region == "west", 2.0, 1.0)
    days = rng.integers(0, 30, size=n)
    dates = [np.datetime64("2025-01-01") + np.timedelta64(int(d), "D") for d in days]

    df = pl.DataFrame(
        {
            "id": [f"row-{i:04d}" for i in range(n)],
            "entity": [f"g-{g:03d}" for g in g_ids],
            "ts": pl.Series(dates).cast(pl.Date),
            "y": y,
            "model_a": pred_a,
            "model_b": pred_b,
            "region": region,
            "x": x,
            "w": weights,
        }
    )
    cfg = EvalConfig(
        task="regression",
        seed=42,
        bootstrap_rounds=100,
        inference_rounds=499,
        min_slice_support=50,
        min_verification_groups=20,
        slice_lens="abs_error",
        active_model="B",
        default_pair=("A", "B"),
    )
    report = evaluate(
        df,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="id",
        group_col="entity",
        time_col="ts",
        weight_col="w",
        task="regression",
        config=cfg,
    )
    assert report.schema_version == "1.1"
    assert report.parity["B"].points
    assert report.residual_qq["B"].theoretical
    assert report.trends["B"].periods
    assert any(s.status == "verified" and "west" in s.label for s in report.slices)
    verified = next(s for s in report.slices if s.status == "verified" and "west" in s.label)
    assert (
        verified.weighted_support is not None
        and verified.weighted_support > verified.verification_support
    )
    assert verified.slice_estimate is not None
    assert verified.slice_estimate.interval is not None
    assert verified.slice_estimate.interval.method == "cluster_mean_bootstrap"

    # Markdown / JSON / HTML with --no-samples redacts parity points and sample rows
    redacted_cfg = cfg.model_copy(update={"no_samples": True})
    redacted = evaluate(
        df,
        y_true="y",
        models={"A": "model_a", "B": "model_b"},
        id_col="id",
        group_col="entity",
        time_col="ts",
        weight_col="w",
        task="regression",
        config=redacted_cfg,
    )
    assert redacted.sample_rows == ()
    assert redacted.parity["B"].points == ()
    assert redacted.parity["B"].bins
    assert redacted.comparisons[0].scatter == ()
    assert redacted.comparisons[0].score_bins is not None
    md = redacted.to_markdown()
    assert "MAE" in md and "RMSE" in md and "## Confusion counts" not in md

    # CLI end-to-end check
    csv_path = tmp_path / "reg.csv"
    html_path = tmp_path / "reg.html"
    json_path = tmp_path / "reg.json"
    df.write_csv(csv_path)
    exe = Path(sys.executable).with_name("evalscope-studio")
    subprocess.run(
        [
            str(exe),
            "report",
            str(csv_path),
            "--task",
            "regression",
            "--y-true",
            "y",
            "--id-col",
            "id",
            "--group-col",
            "entity",
            "--time-col",
            "ts",
            "--weight-col",
            "w",
            "--model",
            "A=model_a",
            "--model",
            "B=model_b",
            "--html",
            str(html_path),
            "--json",
            str(json_path),
        ],
        check=True,
        timeout=30,
    )
    loaded_json = EvaluationReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert loaded_json.schema_version == "1.1"
    assert loaded_json.metadata.task == "regression"


def test_regression_api_and_offline_browser_parity(chromium: Browser, tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(20)],
            "y": [float(i) for i in range(20)],
            "m1": [float(i) + (1.0 if i % 2 == 0 else -0.5) for i in range(20)],
            "m2": [float(i) + 0.25 for i in range(20)],
            "w": [1.0 + (i % 3) for i in range(20)],
        }
    )
    csv_path = tmp_path / "reg_browser.csv"
    df.write_csv(csv_path)
    app = create_app(port=8421, token="reg-tok")
    with TestClient(app, base_url="http://127.0.0.1:8421") as client:
        resp = client.post(
            "/api/dataset/load",
            json={
                "path": str(csv_path),
                "task": "regression",
                "y_true": "y",
                "models": {"M1": "m1", "M2": "m2"},
                "id_col": "id",
                "weight_col": "w",
            },
            headers={"X-EvalScope-Token": "reg-tok"},
        )
        assert resp.status_code == 200, resp.text
        ver = resp.json()["dataset_version"]
        assert client.post("/api/overview", json={"dataset_version": ver}).status_code == 200
        assert client.post("/api/compare", json={"dataset_version": ver}).status_code == 200
        rows_resp = client.post(
            "/api/rows", json={"dataset_version": ver, "model": "M1", "page": 1, "page_size": 5}
        )
        assert rows_resp.status_code == 200
        # Largest absolute error first (1.0)
        assert rows_resp.json()["rows"][0]["id"] in {f"r{i}" for i in range(0, 20, 2)}

    # Also verify offline file:// snapshot rendering in Chromium and v1.0 fixture loading
    v1_snap = EvalSnapshot.model_validate_json(_FIXTURE_V1.read_text(encoding="utf-8"))
    assert v1_snap.schema_version == "1.0"

    artifact = tmp_path / "reg-offline.html"
    evaluate(
        df,
        y_true="y",
        models={"M1": "m1", "M2": "m2"},
        id_col="id",
        weight_col="w",
        task="regression",
        config=EvalConfig(task="regression", bootstrap_rounds=50),
        include_slices=False,
    ).to_html(artifact)

    ctx = chromium.new_context(offline=True)
    ctx.set_default_timeout(8_000)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(artifact.as_uri())
        page.get_by_text("Parity & residual diagnostics").wait_for()
        assert page.get_by_text("Confusion matrix").count() == 0
        assert page.get_by_role("button", name="Residual trends").is_visible()
        assert not errors
    finally:
        ctx.close()
