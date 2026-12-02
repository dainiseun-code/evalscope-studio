"""Live-to-file:// end-to-end checks in real headless Chromium."""

from __future__ import annotations

import csv
import json
import re
import socket
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import polars as pl
import pytest
from browser_support import (
    artifact_size,
    embedded_snapshot,
    offline_browser,
)
from browser_support import (
    chromium as chromium,
)

from evalscope import EvalConfig, evaluate, launch

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

expect = pytest.importorskip(
    "playwright.sync_api",
    reason="Playwright browser extra unavailable",
).expect

_ONLY_A = {"kind": "disagreement", "a": "A", "b": "B", "quadrant": "only_a_right"}
_SECRET = "E7_PRIVATE_ID_8fa922450c"


def _export(page: Page, target: Path, *, fmt: str = "html", redacted: bool = False) -> None:
    menu = page.locator("details.report-export")
    if menu.get_attribute("open") is None:
        menu.get_by_text("Export report", exact=True).click()
    menu.get_by_label("Report format").select_option(fmt)
    menu.get_by_label("Omit sample records").set_checked(redacted)
    with page.expect_download() as ready:
        menu.get_by_role("button", name="Download report").click()
    download = ready.value
    assert download.suggested_filename.endswith(f".{fmt}")
    download.save_as(target)
    assert target.stat().st_size > 0


def _pair_interval(page: Page):
    table = page.get_by_role("table", name="Paired population estimates at captured points")
    return table.get_by_role("row", name=re.compile(r"^f1\b", re.I)).get_by_role("cell").nth(2)


def _ids(table):
    return table.locator("tbody tr td:first-child")


def _views(page: Page):
    return page.get_by_role("navigation", name="Evaluation views")


def _check_stopped(url: str) -> None:
    address = urlsplit(url)
    assert address.hostname is not None and address.port is not None
    with pytest.raises(OSError), socket.create_connection((address.hostname, address.port), 0.5):
        pytest.fail("the live listener stayed up after close")


def test_live_setup_exports_real_offline_snapshot_with_exact_captured_state(
    chromium: Browser,
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "six-row.html"
    with launch(port=0, no_open=True) as server:
        url = server.url
        live_context = chromium.new_context(accept_downloads=True, locale="en-US")
        live_context.set_default_timeout(8_000)
        page = live_context.new_page()
        live_errors = []
        page.on("pageerror", lambda error: live_errors.append(str(error)))
        try:
            page.goto(url)
            expect(page.get_by_role("heading", name="Open a dataset")).to_be_visible()
            with page.expect_response(lambda r: r.url.endswith("/api/overview")) as overview:
                page.get_by_role("button", name="Six-row example").click()
            assert overview.value.ok
            expect(page.get_by_text(re.compile(r"6 population rows.*2 models"))).to_be_visible()
            expect(page.get_by_text(re.compile("held-out", re.I)).first).to_be_visible()

            # Off-grid threshold: 0.851 keeps only r1 positive for A.
            with page.expect_response(
                lambda r: (
                    r.url.endswith("/api/overview")
                    and r.request.post_data_json.get("points", {}).get("A", {}).get("threshold")
                    == 0.851
                )
            ) as changed:
                page.get_by_label("A exact scalar threshold").fill("0.851")
            assert changed.value.ok
            live_overview = changed.value.json()
            assert live_overview["confusions"]["A"] == {"TP": 1, "FP": 0, "FN": 2, "TN": 3}
            with page.expect_response(lambda r: r.url.endswith("/api/compare")) as compared:
                _views(page).get_by_role("button", name="Model comparison").click()
            assert compared.value.ok
            live_pair = compared.value.json()["comparison"]
            ci = live_pair["deltas"]["f1"]["interval"]
            assert ci and ci["valid_draws"] == 500
            expect(_pair_interval(page)).to_contain_text("95%")
            live_interval_text = _pair_interval(page).inner_text()

            cell = page.get_by_role("button", name="Only A right: 1 of 6 rows")
            with page.expect_response(
                lambda r: (
                    r.url.endswith("/api/rows")
                    and r.request.post_data_json.get("filters") == [_ONLY_A]
                )
            ) as queried:
                cell.press("Enter")
            assert queried.value.ok
            live_rows = queried.value.json()
            assert live_rows["total"] == 1
            assert [row["id"] for row in live_rows["rows"]] == ["r5"]
            expect(cell).to_have_attribute("aria-pressed", "true")
            expect(page.get_by_text("1 matching population rows")).to_be_visible()
            expect(_ids(page.locator("table.records"))).to_have_text(["r5"])

            with page.expect_response(
                lambda r: (
                    r.url.endswith("/api/rows") and r.request.post_data_json.get("sort_by") == "id"
                )
            ) as sorted_reply:
                page.locator("table.records").get_by_role("button", name="id", exact=True).click()
            assert sorted_reply.value.ok
            _export(page, artifact)
            assert not live_errors
        finally:
            live_context.close()
    _check_stopped(url)

    on_disk, compressed = artifact_size(artifact)
    assert 0 < compressed < on_disk
    _, envelope = embedded_snapshot(artifact.read_text(encoding="utf-8"))
    report, state = envelope["report"], envelope["state"]
    assert state["active_view"] == "comparison"
    assert state["pair"] == ["A", "B"] and state["active_model"] == "B"
    assert state["lens"] == "model_b_regression"
    assert state["matched"] == 1 and state["filters"] == [_ONLY_A]
    assert state["sort_by"] == "id" and not state["descending"]
    assert state["operating_points"] == live_overview["operating_points"]
    assert report["confusions"] == live_overview["confusions"]
    captured_pair = next(
        p for p in report["comparisons"] if (p["model_a"], p["model_b"]) == ("A", "B")
    )
    assert captured_pair["quadrants"] == live_pair["quadrants"]
    assert captured_pair["deltas"] == live_pair["deltas"]
    (cohort,) = [c for c in report["cohorts"] if c["filters"] == [_ONLY_A]]
    assert cohort["total"] == 1
    assert [report["sample_rows"][i]["id"] for i in cohort["sample_indices"]] == ["r5"]

    with offline_browser(chromium, clipboard_fallback=True) as (_, page, trace):
        page.goto(artifact.as_uri())
        expect(page.get_by_text("Offline snapshot", exact=True)).to_be_visible()
        expect(_views(page).get_by_role("button", name="Model comparison")).to_have_attribute(
            "aria-pressed",
            "true",
        )
        expect(page.get_by_role("button", name="Only A right: 1 of 6 rows")).to_have_attribute(
            "aria-pressed",
            "true",
        )
        expect(_pair_interval(page)).to_have_text(live_interval_text, use_inner_text=True)
        expect(page.get_by_label("Model A", exact=True)).to_have_value("A")
        expect(page.get_by_label("Model B", exact=True)).to_have_value("B")
        expect(page.get_by_role("combobox", name="Active model", exact=True)).to_have_value("B")
        expect(
            page.get_by_text(re.compile(r"\b1 (?:matching )?population (?:rows?|matches)")).first
        ).to_be_visible()
        samples = page.get_by_role("table", name="Embedded sample matches")
        expect(_ids(samples)).to_have_text(["r5"])

        page.get_by_text(re.compile(r"^(Captured filter code|Reproduce this filter)$")).click()
        page.get_by_role("button", name=re.compile(r"Copy filter code", re.I)).click()
        clipboard = page.evaluate("window.__evalscopeTestClipboard")
        assert clipboard["attempts"] == 1 and len(clipboard["fallback"]) == 1
        assert clipboard["fallback"][0] == cohort["polars_code"]
        expect(page.get_by_text("Filter code copied.", exact=True)).to_be_visible()

        with page.expect_download() as sample_ready:
            page.get_by_role(
                "button", name=re.compile(r"(download|export).*sample.*csv", re.I)
            ).click()
        sample = tmp_path / "embedded-sample.csv"
        sample_ready.value.save_as(sample)
        with sample.open(encoding="utf-8", newline="") as stream:
            assert [r["id"] for r in csv.DictReader(stream)] == ["r5"]
        for fmt, content in (("JSON", report), ("Markdown", envelope["markdown"])):
            with page.expect_download() as summary:
                page.get_by_role("button", name=f"Download captured {fmt}").click()
            suffix = "json" if fmt == "JSON" else "md"
            local = tmp_path / f"summary.{suffix}"
            summary.value.save_as(local)
            text = local.read_text(encoding="utf-8")
            assert (json.loads(text) if fmt == "JSON" else text) == content

        page.get_by_role("button", name="Reset filters", exact=True).click()
        expect(_ids(samples)).to_have_count(6)
        id_header = samples.get_by_role("columnheader", name=re.compile(r"^id\b"))
        id_header.get_by_role("button").click()
        expect(_ids(samples)).to_have_text(["r6", "r5", "r4", "r3", "r2", "r1"])
        id_header.get_by_role("button").click()
        expect(_ids(samples)).to_have_text(["r1", "r2", "r3", "r4", "r5", "r6"])

        page.get_by_label("Search embedded text").fill("r2")
        page.get_by_role("button", name="Apply sample search").click()
        expect(page.get_by_text("Population total unavailable", exact=True)).to_be_visible()
        expect(_ids(samples)).to_have_text(["r2"])
        page.get_by_role("button", name="Reset filters", exact=True).click()

        _views(page).get_by_role("button", name="Overview & operating point").click()
        expect(page.get_by_text(re.compile(r"Captured: Score ≥ 0\.851"))).to_be_visible()
        page.get_by_role("button", name="A: False positives, 0 rows").click()
        expect(page.get_by_text("0 matching population rows", exact=True)).to_be_visible()
        expect(
            page.get_by_text("No population rows match these filters.", exact=True)
        ).to_be_visible()
        page.get_by_role("button", name="Reset filters", exact=True).click()
        slider = page.get_by_role("slider", name=re.compile(r"A.*(?:preview|grid)", re.I))
        slider.press("End")
        expect(slider).to_have_attribute("aria-valuetext", "Score at least 1")
        expect(page.get_by_text("Preview at ≥ 1.", exact=False)).to_be_visible()
        expect(page.get_by_role("button", name="A: False negatives, 3 rows")).to_be_visible()
        _views(page).get_by_role("button", name="Model comparison").click()
        expect(_pair_interval(page)).to_have_text(live_interval_text, use_inner_text=True)
        page.get_by_role("button", name="Swap A and B").click()
        expect(page.get_by_label("Model A", exact=True)).to_have_value("B")
        expect(page.get_by_label("Model B", exact=True)).to_have_value("A")

        def four_places(value: float) -> str:
            return f"{value:.4f}".rstrip("0").rstrip(".")

        swapped = f"95% [{four_places(-ci['upper'])}, {four_places(-ci['lower'])}]"
        expect(_pair_interval(page)).to_contain_text(swapped)
        page.get_by_role("button", name="Restore captured state").click()
        expect(page.get_by_role("button", name="Only A right: 1 of 6 rows")).to_have_attribute(
            "aria-pressed",
            "true",
        )
        expect(_ids(samples)).to_have_text(["r5"])
        trace.assert_clean(page)


def test_redacted_live_menu_exports_omit_planted_search_from_dom_and_artifacts(
    chromium: Browser,
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    frame = six_row_oracle.with_columns(
        pl.when(pl.col("id") == "r5").then(pl.lit(_SECRET)).otherwise(pl.col("id")).alias("id"),
    )
    html, js = tmp_path / "redacted.html", tmp_path / "redacted.json"
    with launch(
        frame,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        port=0,
        no_open=True,
    ) as server:
        url = server.url
        live = chromium.new_context(accept_downloads=True)
        live.set_default_timeout(8_000)
        page = live.new_page()
        try:
            page.goto(url)
            page.get_by_label("Search rows").fill(_SECRET)
            page.get_by_role("button", name="Apply search").click()
            expect(page.get_by_text("1 matching population rows")).to_be_visible()
            expect(_ids(page.locator("table.records"))).to_have_text([_SECRET])
            _views(page).get_by_role("button", name="Model comparison").click()
            _export(page, html, redacted=True)
            _export(page, js, fmt="json", redacted=True)
        finally:
            live.close()
    _check_stopped(url)
    source, json_source = html.read_text(encoding="utf-8"), js.read_text(encoding="utf-8")
    raw, envelope = embedded_snapshot(source)
    assert all(_SECRET not in text for text in (source, raw, json_source))
    assert envelope["report"] == json.loads(json_source)
    report = envelope["report"]
    assert report["privacy"] == {"population_total": 6, "sample_cap": 0, "redacted": True}
    assert report["sample_rows"] == [] and all(not c["sample_indices"] for c in report["cohorts"])
    assert envelope["state"]["matched"] == 1
    assert report["cohorts"][0]["total"] == 1
    assert envelope["state"]["filters"] == [{"kind": "redacted", "label": "Filter redacted"}]
    (pair,) = report["comparisons"]
    assert pair["scatter"] == [] and sum(map(sum, pair["score_bins"]["counts"])) == 6
    with offline_browser(chromium, viewport={"width": 390, "height": 844}) as (_, page, trace):
        page.goto(html.as_uri())
        expect(
            page.get_by_role("button", name="Remove Filter redacted", exact=True)
        ).to_be_visible()
        expect(
            page.get_by_text(re.compile(r"\b1 (?:matching )?population (?:rows?|matches)")).first
        ).to_be_visible()
        expect(page.get_by_text(re.compile("Row-level scores omitted", re.I))).to_be_visible()
        expect(page.get_by_text("Population score density", exact=True)).to_be_visible()
        expect(
            page.get_by_text(re.compile(r"Sample records were (?:omitted|redacted)", re.I))
        ).to_be_visible()
        page.get_by_text("Aggregate score-bin counts", exact=True).click()
        bins = page.get_by_role("table", name="Population counts by score interval")
        assert sum(map(int, bins.get_by_role("cell").all_text_contents())) == 6
        assert _SECRET not in page.content()
        assert _SECRET not in page.locator("body").inner_text()
        assert (
            page.get_by_role("button", name=re.compile("download all matches", re.I)).count() == 0
        )
        trace.assert_clean(page)


def test_single_hard_model_still_supports_verified_slices_and_wide_samples_at_narrow_width(
    chromium: Browser,
    tmp_path: Path,
) -> None:
    rows = range(720)
    truth = [i % 2 for i in rows]
    weak = [(i // 2) % 3 == 0 for i in rows]
    cols = {f"long_feature_heading_{i:02d}": [i] * len(rows) for i in range(28)}
    frame = pl.DataFrame(
        {
            "id": [f"r{i:03d}" for i in rows],
            "y": truth,
            "hard": [bool(y) ^ w for y, w in zip(truth, weak, strict=True)],
            "cohort": ["weak" if w else "clean" for w in weak],
            **cols,
        }
    )
    report = evaluate(
        frame,
        y_true="y",
        models={"Hard": "hard"},
        id_col="id",
        config=EvalConfig(max_sample_rows=8),
    )
    path = tmp_path / "single-hard.html"
    report.to_html(path)
    _, envelope = embedded_snapshot(path.read_text(encoding="utf-8"))
    assert any(r["status"] == "verified" for r in envelope["report"]["slices"])
    with offline_browser(chromium, viewport={"width": 390, "height": 844}) as (_, page, trace):
        page.goto(path.as_uri())
        expect(page.get_by_text(re.compile(r"720 population rows.*1 model"))).to_be_visible()
        _views(page).get_by_role("button", name="Model comparison").click()
        expect(page.get_by_text(re.compile("comparison needs two models", re.I))).to_be_visible()
        _views(page).get_by_role("button", name="Calibration & trends").click()
        expect(page.get_by_text(re.compile("hard predictions only", re.I)).first).to_be_visible()
        _views(page).get_by_role("button", name="Weak-slice discovery").click()
        expect(page.get_by_text("Verified", exact=True).first).to_be_visible()
        samples = page.get_by_role("table", name="Embedded sample matches")
        expect(_ids(samples)).to_have_count(8)
        scroll = samples.locator("..")
        dimensions = scroll.evaluate(
            """el => ({
              rowsWidth: el.scrollWidth, visibleWidth: el.clientWidth,
              documentWidth: document.documentElement.scrollWidth, viewport: innerWidth,
            })"""
        )
        assert dimensions["documentWidth"] <= dimensions["viewport"] + 1, dimensions
        assert dimensions["rowsWidth"] > dimensions["visibleWidth"], dimensions
        trace.assert_clean(page)


def test_mixed_probability_and_hard_snapshot_keeps_available_diagnostics(
    chromium: Browser,
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    frame = six_row_oracle.with_columns((pl.col("B") >= 0.5).alias("hard"))
    report = evaluate(frame, y_true="y", models={"A": "A", "Hard": "hard"}, id_col="id")
    path = tmp_path / "mixed.html"
    report.to_html(path)
    with offline_browser(chromium) as (_, page, trace):
        page.goto(path.as_uri())
        expect(page.get_by_role("slider", name="A preview threshold")).to_be_visible()
        assert page.get_by_role("slider", name="Hard preview threshold").count() == 0
        expect(page.get_by_text(re.compile("Hard predictions only", re.I)).first).to_be_visible()
        _views(page).get_by_role("button", name="Model comparison").click()
        expect(page.get_by_role("button", name="Only A right: 1 of 6 rows")).to_be_visible()
        expect(_pair_interval(page)).to_contain_text("500 of 500 valid draws")
        assert page.get_by_text("Sampled scores by observed label", exact=True).count() == 0
        trace.assert_clean(page)


def test_unsupported_snapshot_version_is_explained_without_network(
    chromium: Browser,
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    path = tmp_path / "unsupported.html"
    evaluate(six_row_oracle, y_true="y", models={"A": "A"}, id_col="id").to_html(path)
    source = path.read_text(encoding="utf-8")
    raw, _ = embedded_snapshot(source)
    changed = raw.replace('"schema_version":"1.0"', '"schema_version":"99.0"', 1)
    assert changed != raw
    path.write_text(source.replace(raw, changed, 1), encoding="utf-8")
    with offline_browser(chromium) as (_, page, trace):
        page.goto(path.as_uri())
        expect(page.get_by_role("heading", name="Report unavailable")).to_be_visible()
        expect(page.get_by_role("alert")).to_contain_text("Unsupported snapshot version")
        trace.assert_clean(page)
