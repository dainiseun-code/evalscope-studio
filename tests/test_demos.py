"""E8 regression gate: generated data, real inference, and the demo entry points."""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import polars as pl
import pytest
from browser_support import chromium as chromium
from fastapi.testclient import TestClient
from polars.testing import assert_frame_equal
from sklearn.metrics import roc_auc_score

from evalscope import EvalConfig, EvaluationReport, evaluate, launch
from evalscope.demos import preset_inputs
from evalscope.predicates import predicate_expr
from evalscope.server.app import create_app

if TYPE_CHECKING:
    from playwright.sync_api import Browser

_CREDIT_MODELS = ("baseline_lr", "gbdt_v1", "gbdt_calibrated")
_BASE, _B, _CAL = _CREDIT_MODELS
_FRAUD_MODELS = ("fraud_v1", "fraud_v2")
_CREDIT = "credit-showdown"
_FRAUD = "imbalanced-fraud"
_HTTP_BASE = "http://127.0.0.1:8421"
_TOKEN = "X-EvalScope-Token"


def _config(options: dict[str, Any]) -> EvalConfig:
    return EvalConfig.model_validate(options["config"])


def _scores(frame: pl.DataFrame, options: dict[str, Any], model: str) -> np.ndarray:
    return frame[options["models"][model].removesuffix(":prob")].to_numpy()


def _truth(frame: pl.DataFrame, options: dict[str, Any]) -> np.ndarray:
    return frame[options["y_true"]].to_numpy().astype(bool)


@pytest.mark.parametrize(("preset", "expected_rows"), [(_CREDIT, 20_000), (_FRAUD, 25_000)])
def test_presets_return_reproducible_ordinary_rows_and_public_mappings(
    preset: str,
    expected_rows: int,
) -> None:
    frame, options = preset_inputs(preset)
    repeat, again = preset_inputs(preset)
    assert_frame_equal(frame, repeat)
    assert options == again
    assert frame.height == expected_rows
    assert options["display_name"]
    y_true, id_col, models = options["y_true"], options["id_col"], options["models"]
    assert y_true in frame.columns and id_col in frame.columns
    assert frame[id_col].n_unique() == frame.height and frame[id_col].null_count() == 0
    assert set(frame[y_true].to_list()) == {0, 1}
    assert {"report", "slices", "comparisons", "leaderboard"}.isdisjoint(options)
    config = _config(options)
    assert config.threshold == 0.50
    assert config.bootstrap_rounds == 500
    assert config.min_slice_support == 50 and config.min_verification_groups == 30
    assert config.interval_level == 0.95 and config.fdr == 0.05
    for name in models:
        score = _scores(frame, options, name)
        assert np.all(np.isfinite(score) & (score >= 0) & (score <= 1))

    different, new_options = preset_inputs(preset, seed=1204)
    repeated_different, repeated_options = preset_inputs(preset, seed=1204)
    assert_frame_equal(different, repeated_different)
    assert new_options == repeated_options
    assert not np.array_equal(_truth(frame, options), _truth(different, new_options))
    if preset == _CREDIT:
        assert tuple(models) == _CREDIT_MODELS
        assert config.default_pair == (_BASE, _B)
        assert config.active_model == _B and config.slice_lens == "fnr"
        assert (y_true, id_col, options["group_col"], options["time_col"]) == (
            "defaulted",
            "loan_id",
            "customer_id",
            "decision_date",
        )
        assert frame[options["group_col"]].n_unique() < frame.height
        assert frame[options["group_col"]].null_count() == 0
        assert options["time_col"] in frame.columns
    else:
        assert tuple(models) == config.default_pair == _FRAUD_MODELS
        assert config.active_model == _FRAUD_MODELS[1]
        assert (y_true, id_col, options["time_col"]) == (
            "is_fraud",
            "transaction_id",
            "transaction_date",
        )


def test_six_row_preset_preserves_worked_example(six_row_oracle: pl.DataFrame) -> None:
    frame, options = preset_inputs("six-row")
    assert_frame_equal(frame, six_row_oracle)
    assert options["y_true"] == "y" and options["id_col"] == "id"
    assert options["models"] == {"A": "A", "B": "B"}


@pytest.fixture(scope="module")
def credit() -> tuple[pl.DataFrame, dict[str, Any], EvaluationReport]:
    frame, options = preset_inputs(_CREDIT)
    return frame, options, evaluate(frame, **options)


@pytest.fixture(scope="module")
def fraud() -> tuple[pl.DataFrame, dict[str, Any], EvaluationReport]:
    frame, options = preset_inputs(_FRAUD)
    return frame, options, evaluate(frame, **options)


def _value(report: EvaluationReport, model: str, metric: str) -> float:
    value = report.leaderboard[model][metric].value
    assert value is not None, (model, metric)
    return value


def _affected_gap(report: EvaluationReport, model: str) -> tuple[float, float]:
    affected = report.calibration[model]["uniform"].bins[7:9]
    assert [(b.left, b.right) for b in affected] == [(0.7, 0.8), (0.8, 0.9)]
    n = sum(b.count for b in affected)
    assert n >= 100
    gaps = []
    for b in affected:
        assert b.mean_score is not None and b.observed_rate is not None
        gaps.append((b.count, b.mean_score - b.observed_rate))
    return (
        sum(count * gap for count, gap in gaps) / n,
        sum(count * abs(gap) for count, gap in gaps) / n,
    )


def _blindspot(frame: pl.DataFrame) -> np.ndarray:
    return (
        frame.select((pl.col("tenure_months") < 3) & (pl.col("region") == "west"))
        .to_series()
        .to_numpy()
    )


def test_credit_b_has_higher_auc_but_overconfidence_and_calibration_correction(
    credit: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
) -> None:
    frame, options, report = credit
    base_auc = _value(report, _BASE, "roc_auc")
    b_auc = _value(report, _B, "roc_auc")
    assert base_auc == pytest.approx(0.79, abs=0.03, rel=0)
    assert b_auc == pytest.approx(0.86, abs=0.03, rel=0)
    assert b_auc > base_auc
    assert _value(report, _CAL, "roc_auc") == pytest.approx(b_auc, abs=1e-8, rel=0)
    distorted, distorted_abs = _affected_gap(report, _B)
    _, baseline_abs = _affected_gap(report, _BASE)
    assert distorted > 0.08
    assert baseline_abs < distorted_abs
    assert _value(report, _CAL, "brier") < _value(report, _B, "brier")
    assert _value(report, _CAL, "ece") < _value(report, _B, "ece")
    assert _value(report, _CAL, "expected_cost") < _value(report, _B, "expected_cost")
    b, corrected = (_scores(frame, options, m) for m in (_B, _CAL))
    assert np.count_nonzero((b >= 0.50) != (corrected >= 0.50)) > 0


def test_credit_planted_fnr_ratio_and_baseline_advantage_survive_calibration(
    credit: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
) -> None:
    frame, options, report = credit
    y, planted = _truth(frame, options), _blindspot(frame)
    assert int(np.count_nonzero(y & planted)) >= 200

    def fnr(name: str, population: np.ndarray) -> float:
        threshold = report.operating_points[name].threshold
        assert threshold == 0.5
        p = _scores(frame, options, name)
        return float(np.mean(p[y & population] < threshold))

    overall = np.ones(len(y), dtype=bool)
    assert fnr(_B, planted) / fnr(_B, overall) == pytest.approx(2.5, abs=0.35, rel=0)
    assert fnr(_BASE, planted) < fnr(_B, planted)
    assert fnr(_CAL, planted) / fnr(_CAL, overall) >= 1.75
    assert fnr(_BASE, planted) < fnr(_CAL, planted)


def test_credit_time_panel_shows_the_last_four_weeks_of_decay(
    credit: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
) -> None:
    frame, options, report = credit
    dates = frame[options["time_col"]].cast(pl.Date).to_numpy()
    elapsed = int((dates.max() - dates.min()) / np.timedelta64(1, "D"))
    assert 165 <= elapsed <= 200
    y, b = _truth(frame, options), _scores(frame, options, _B)
    late = dates >= dates.max() - np.timedelta64(27, "D")
    early_auc = roc_auc_score(y[~late], b[~late])
    late_auc = roc_auc_score(y[late], b[late])
    assert early_auc - late_auc >= 0.04
    trends = report.trends[_B]
    assert trends.period == "week" and trends.invalid_times == 0
    assert sum(p.count for p in trends.periods) == frame.height
    auc = [period.roc_auc for period in trends.periods]
    assert len(auc) >= 24 and all(value is not None for value in auc)
    assert np.mean(auc[-8:-4]) - np.mean(auc[-4:]) >= 0.04


def test_credit_real_rules_verify_fnr_and_ordered_regressions_but_not_noise(
    credit: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
) -> None:
    frame, options, report = credit
    y, blind = _truth(frame, options), _blindspot(frame)
    a, b = (_scores(frame, options, m) >= 0.5 for m in (_BASE, _B))
    regressed = (a == y) & (b != y)
    comparison = report.compare(_BASE, _B)
    assert comparison.quadrants is not None
    assert comparison.quadrants["only_a_right"] == int(np.count_nonzero(regressed))
    assert float(np.mean(regressed[blind])) > float(np.mean(regressed[~blind]))

    for lens in ("fnr", "model_b_regression"):
        pair = (_BASE, _B) if lens == "model_b_regression" else None
        (run,) = [
            run for run in report.slice_runs if (run.model, run.lens, run.pair) == (_B, lens, pair)
        ]
        verified = []
        for result in run.results:
            if result.predicate is not None and result.status == "verified":
                member = frame.select(predicate_expr(result.predicate)).to_series().fill_null(False)
                if np.array_equal(member.to_numpy(), blind):
                    verified.append(result)
        assert verified, (lens, [(r.label, r.status, r.reasons) for r in run.results])
        for result in verified:
            assert result.lift is not None and result.lift.interval is not None
            assert result.lift.interval.lower > 0
            assert result.q_value is not None and result.q_value < 0.05
            assert result.verification_support >= 50
            assert result.effective_slice_groups is not None and result.effective_slice_groups >= 30
            assert result.effective_complement_groups is not None
            assert result.effective_complement_groups >= 30

    noise_columns = [name for name in frame.columns if "noise" in name.lower()]
    assert noise_columns and max(frame[name].n_unique() for name in noise_columns) >= 20
    noise = [
        result
        for run in report.slice_runs
        for result in run.results
        if result.predicate is not None
        and any(name in result.predicate.model_dump_json() for name in noise_columns)
    ]
    assert any(r.status == "exploratory" and (r.discovery_lift or 0) > 0 for r in noise)
    assert not any(r.status == "verified" for r in noise)


def test_fraud_retains_rare_prevalence_and_ap_beats_random_ranking_and_baseline(
    fraud: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
) -> None:
    frame, options, report = fraud
    baseline, better = _FRAUD_MODELS
    prev = float(np.mean(_truth(frame, options)))
    assert prev == pytest.approx(0.015, abs=0.003, rel=0)
    assert _value(report, baseline, "average_precision") > prev
    assert _value(report, better, "average_precision") > _value(
        report, baseline, "average_precision"
    )
    assert _value(report, better, "roc_auc") > _value(report, baseline, "roc_auc")
    assert _value(report, better, "average_precision") >= 5 * prev


def _ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    return response.json()


def test_fraud_setup_top_two_percent_csv_and_high_confidence_fn_order(
    fraud: tuple[pl.DataFrame, dict[str, Any], EvaluationReport],
    tmp_path: Path,
) -> None:
    frame, options, report = fraud
    _, model = _FRAUD_MODELS
    column = options["models"][model].removesuffix(":prob")
    identifier = options["id_col"]
    y, scores = _truth(frame, options), _scores(frame, options, model)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    assert scores[order[499]] == scores[order[500]] == 0.30
    identifiers = frame[identifier].to_list()
    expected = [identifiers[i] for i in order[:500]]
    with TestClient(create_app(), base_url=_HTTP_BASE) as client:
        headers = {_TOKEN: client.app.state.launch_token}
        assert _ok(client.get("/api/state"))["status"] == "setup"
        loaded = _ok(client.post("/api/dataset/load", headers=headers, json={"preset": _FRAUD}))
        assert loaded["metadata"]["row_count"] == frame.height == 25_000
        assert loaded["metadata"]["display_name"] == options["display_name"]
        assert loaded["metadata"]["model_names"] == list(options["models"])
        prefix = {"dataset_version": loaded["dataset_version"], "model": model}
        solved = _ok(
            client.post(
                "/api/threshold/solve",
                json={
                    **prefix,
                    "method": "top_k",
                    "capacity_percent": 2.0,
                },
            )
        )
        point = solved["point"]
        assert point["method"] == "capacity"
        assert point["capacity_rows"] == solved["alert_count"] == 500
        assert solved["achieved"] == 0.02
        assert point["cutoff"] == scores[order[499]] and point["tie_ordinal"] == order[499]
        query = {
            **prefix,
            "points": {model: point},
            "page_size": 7,
            "filters": [{"kind": "decision", "model": model, "positive": True}],
            "sort_by": column,
            "descending": True,
        }
        rows = _ok(client.post("/api/rows", json=query))
        assert rows["total"] == 500
        assert [row[identifier] for row in rows["rows"]] == expected[:7]
        downloaded = client.post(
            "/api/export/rows", headers=headers, json=query | {"format": "csv"}
        )
        assert downloaded.status_code == 200, downloaded.text
        assert downloaded.headers["content-type"].startswith("text/csv")
        artifact = tmp_path / "alerts.csv"
        artifact.write_bytes(downloaded.content)
        with artifact.open(newline="", encoding="utf-8") as stream:
            ids = [row[identifier] for row in csv.DictReader(stream)]
        assert len(ids) == len(set(ids)) == 500
        assert ids == expected
        assert ids[-1] == "txn-0004070"
        assert "txn-0004854" not in ids

        fn = _ok(
            client.post(
                "/api/rows",
                json={
                    **prefix,
                    "filters": [{"kind": "confusion", "model": model, "cell": "FN"}],
                    "page_size": 10,
                },
            )
        )
        threshold = report.operating_points[model].threshold
        assert threshold == 0.50
        misses = sorted(np.flatnonzero(y & (scores < threshold)), key=lambda i: (scores[i], i))
        assert fn["total"] == report.confusions[model]["FN"] == len(misses) > 10
        assert [row[identifier] for row in fn["rows"]] == [identifiers[i] for i in misses[:10]]
        assert [row[identifier] for row in fn["rows"][:3]] == [
            "txn-0001812",
            "txn-0002218",
            "txn-0003806",
        ]
        assert 1 - scores[misses[0]] >= 0.99


@contextmanager
def _cli_demo_url(tmp_path: Path) -> Iterator[str]:
    """Read the readiness line from a regular file, never a blocking pipe."""
    executable = Path(sys.executable).with_name("evalscope")
    stdout, stderr = tmp_path / "demo-stdout.log", tmp_path / "demo-stderr.log"
    with stdout.open("wb") as out, stderr.open("wb") as err:
        child = subprocess.Popen(
            [str(executable), "demo", "--port", "0", "--no-open"],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
        )
        try:
            deadline = monotonic() + 15
            while True:
                published = stdout.read_text(encoding="utf-8", errors="replace")
                match = re.search(
                    r"^EvalScope Studio: (http://127\.0\.0\.1:\d+)\r?$", published, re.M
                )
                if match is not None:
                    break
                if child.poll() is not None or monotonic() >= deadline:
                    pytest.fail(
                        f"Demo did not publish readiness (exit={child.poll()!r}): "
                        f"stdout={published!r}, stderr={stderr.read_text(errors='replace')!r}"
                    )
                sleep(0.025)
            yield match[1]
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)


def test_default_demo_command_serves_real_credit_preset(tmp_path: Path) -> None:
    with (
        _cli_demo_url(tmp_path) as url,
        httpx.Client(
            base_url=url,
            timeout=5,
            trust_env=False,
        ) as client,
    ):
        state = _ok(client.get("/api/state"))
        assert state["status"] == "loaded"
        assert state["metadata"]["row_count"] == 20_000
        assert state["metadata"]["model_names"] == list(_CREDIT_MODELS)
        assert state["config"]["default_pair"] == [_BASE, _B]
        assert client.get("/").status_code == 200


def test_browser_setup_loads_credit_preset(chromium: Browser) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    with launch(port=0, no_open=True) as server:
        context = chromium.new_context(locale="en-US")
        context.set_default_timeout(20_000)
        page = context.new_page()
        try:
            page.goto(server.url)
            expect(page.get_by_role("heading", name="Open a dataset")).to_be_visible()
            with page.expect_response(
                lambda response: response.url.endswith("/api/dataset/load")
            ) as request:
                page.get_by_role("button", name="Credit showdown", exact=True).click()
            assert request.value.ok
            # The setup reload can make a browser-managed POST body unavailable even
            # after Chromium emits its response headers. Read authoritative state via
            # a separate bounded loopback request instead of awaiting that body.
            with httpx.Client(base_url=server.url, timeout=5, trust_env=False) as client:
                state = _ok(client.get("/api/state"))
            assert state["metadata"]["model_names"] == list(_CREDIT_MODELS)
            expect(page.get_by_text(re.compile(r"20,000 population rows.*3 models"))).to_be_visible(
                timeout=25_000,
            )
        finally:
            context.close()
