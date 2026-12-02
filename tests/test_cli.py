"""Headless and live CLI contracts, including file-safety preflight."""

import json
import os
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from typer.testing import CliRunner

from evalscope import evaluate
from evalscope.cli import app
from evalscope.models import EvaluationReport, SearchFilter, SnapshotState

runner = CliRunner()


@pytest.fixture
def table(six_row_oracle: pl.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "predictions.csv"
    six_row_oracle.write_csv(path)
    return path


def _report(path: Path | str, *options: str) -> list[str]:
    return [
        "report",
        str(path),
        "--y-true",
        "y",
        "--id-col",
        "id",
        "--model",
        "A=A:prob",
        "--model",
        "B=B",
        *options,
    ]


def test_cli_schema_prints_only_json() -> None:
    result = runner.invoke(app, ["schema"])
    assert result.exit_code == 0, result.output
    assert not result.stderr
    assert json.loads(result.stdout) == EvaluationReport.model_json_schema()


def test_report_multi_output_headless_and_redacted(
    table: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_launched(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("The report command tried to launch the server.")

    monkeypatch.setattr("evalscope.cli.launch", fail_if_launched)
    html, json_out, md = (tmp_path / f"report.{ext}" for ext in ("html", "json", "md"))
    result = runner.invoke(
        app,
        _report(
            table,
            "--html",
            str(html),
            "--json",
            str(json_out),
            "--markdown",
            str(md),
            "--max-sample-rows",
            "20",
            "--no-samples",
        ),
    )
    assert result.exit_code == 0, result.output
    assert not result.stdout
    report = EvaluationReport.model_validate_json(json_out.read_bytes())
    assert report.metadata.row_count == 6 and report.privacy.redacted and not report.sample_rows
    assert report.comparisons[0].score_bins is not None and not report.comparisons[0].scatter
    assert 'id="evalscope-snapshot"' in html.read_text(encoding="utf-8")
    text = md.read_text(encoding="utf-8")
    assert text == report.to_markdown()
    assert all(s in text for s in ("Accuracy", "Paired interval", "held-out", "Weak slices"))


def test_report_stdout_and_nonblocking_upstream_failure(table: Path, tmp_path: Path) -> None:
    audit = tmp_path / "splitlint.json"
    audit.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "metadata": {"tool_version": "1.1.0"},
                "verdict": {
                    "status": "fail",
                    "counts": {
                        "confirmed_violation": 1,
                        "potential_risk": 0,
                        "not_run": 0,
                        "passed": 3,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, _report(table, "--splitlint-report", str(audit)))
    assert result.exit_code == 0, result.output
    assert "**Upstream split audit:** Fail" in result.stdout
    assert "**Prediction provenance:** Use held-out" in result.stdout


def test_joined_cli_preserves_typed_label_and_rightmost_path_delimiter(tmp_path: Path) -> None:
    base, a, b, output = (
        tmp_path / name for name in ("base.parquet", "a:row.csv", "b.csv", "r.json")
    )
    pl.DataFrame(
        {
            "id": ["001", "1"],
            "y": ["001", "negative"],
            "cluster": ["a", "b"],
            "date": ["2025-01-01", "2025-01-02"],
            "omit": [4, 5],
        }
    ).write_parquet(base)
    pl.DataFrame({"id": ["1", "001"], "p": [0.1, 0.9]}).write_csv(a)
    pl.DataFrame({"id": ["1", "001"], "p": [0, 1]}).write_csv(b)
    result = runner.invoke(
        app,
        [
            "report",
            "--base",
            str(base),
            "--y-true",
            "y",
            "--id-col",
            "id",
            "--model-file",
            f"A={a}:p:prob",
            "--model-file",
            f"B={b}:p:hard",
            "--pos-label",
            "001",
            "--max-sample-rows",
            "0",
            "--json",
            str(output),
            "--group-col",
            "cluster",
            "--time-col",
            "date",
            "--exclude-col",
            "omit",
        ],
    )
    assert result.exit_code == 0, result.output
    report = EvaluationReport.model_validate_json(output.read_bytes())
    assert report.metadata.pos_label == "001"
    assert report.metadata.models[1].kind == "hard"
    assert report.metadata.effective_features == ()
    assert report.confusions["A"] == report.confusions["B"] == dict(TP=1, FP=0, FN=0, TN=1)
    assert report.privacy.redacted
    assert "Unavailable — Hard predictions only" in report.to_markdown()


@pytest.mark.parametrize(
    ("labels", "argument", "actual"),
    [
        (pl.Series("truth", [False, True]), "FALSE", False),
        (pl.Series("truth", [0.1, 0.2], dtype=pl.Float32), "0.1", 0.10000000149011612),
        (pl.Series("truth", [7, 8]), "7", 7),
    ],
)
def test_explicit_label_matches_truth_column_dtype(
    tmp_path: Path, labels: pl.Series, argument: str, actual: float | int | bool
) -> None:
    data, output = tmp_path / "typed.parquet", tmp_path / "report.json"
    pl.DataFrame({"truth": labels, "p": [0.9, 0.1]}).write_parquet(data)
    result = runner.invoke(
        app,
        [
            "report",
            str(data),
            "--y-true",
            "truth",
            "--model",
            "A=p",
            "--pos-label",
            argument,
            "--json",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = EvaluationReport.model_validate_json(output.read_bytes())
    assert type(report.metadata.pos_label) is type(actual)
    assert report.metadata.pos_label == actual


@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink"])
def test_input_output_overlap_aborts_before_any_writes(
    table: Path, tmp_path: Path, alias: str
) -> None:
    original = table.read_bytes()
    if alias == "same":
        output = table
    elif alias == "relative":
        nested = tmp_path / "nested"
        nested.mkdir()
        output = nested / ".." / table.name
    else:
        output = tmp_path / "alias"
        if alias == "symlink":
            output.symlink_to(table)
        else:
            os.link(table, output)
    html = tmp_path / "report.html"
    result = runner.invoke(app, _report(table, "--html", str(html), "--json", str(output)))
    assert result.exit_code == 2 and "overlaps an input" in result.stderr
    assert not result.stdout and not html.exists()
    assert table.read_bytes() == original


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_output_aliases_are_rejected_before_writing(
    table: Path, tmp_path: Path, alias: str
) -> None:
    first = tmp_path / "first"
    first.write_text("do not alter", encoding="utf-8")
    second = first if alias == "same" else tmp_path / "second"
    if alias == "symlink":
        second.symlink_to(first)
    elif alias == "hardlink":
        os.link(first, second)
    result = runner.invoke(app, _report(table, "--json", str(first), "--markdown", str(second)))
    assert result.exit_code == 2 and "Duplicate output" in result.stderr
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8") == "do not alter"


def test_upstream_input_cannot_be_overwritten(tmp_path: Path, table: Path) -> None:
    audit = tmp_path / "badge.json"
    audit.write_text("keep", encoding="utf-8")
    result = runner.invoke(
        app, _report(table, "--splitlint-report", str(audit), "--json", str(audit))
    )
    assert result.exit_code == 2 and "overlaps an input" in result.stderr
    assert audit.read_text(encoding="utf-8") == "keep"


def test_joined_model_source_cannot_be_overwritten(tmp_path: Path, table: Path) -> None:
    prediction = tmp_path / "joined:predictions.csv"
    prediction.write_text("id,p\nr1,0.1\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "report",
            "--base",
            str(table),
            "--model-file",
            f"M={prediction}:p:prob",
            "--y-true",
            "y",
            "--id-col",
            "id",
            "--json",
            str(prediction),
        ],
    )
    assert result.exit_code == 2 and "overlaps an input" in result.stderr
    assert prediction.read_text(encoding="utf-8") == "id,p\nr1,0.1\n"


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--model", "A=B"], "Duplicate model name"),
        (["--model", "C"], "NAME=VALUE"),
        (["--id-col", "not_here"], "not_here"),
        (["--json", "does-not-exist-dir/file.json"], "Output directory does not exist"),
    ],
)
def test_cli_errors_only_on_stderr(
    table: Path,
    flags: list[str],
    message: str,
) -> None:
    result = runner.invoke(app, _report(table, *flags))
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not result.stdout


def test_open_setup_mapped_open_and_demo_wait(
    monkeypatch: pytest.MonkeyPatch,
    table: Path,
) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    events: list[str] = []

    class Handle:
        url = "http://127.0.0.1:8429"

        def wait(self) -> None:
            events.append("wait")

        def close(self) -> None:
            events.append("close")

    def launch_stub(data: Any, **options: Any) -> Handle:
        calls.append((data, options))
        return Handle()

    monkeypatch.setattr("evalscope.cli.launch", launch_stub)
    for args in (
        ["open", "--no-open", "--port", "0"],
        ["open", str(table), "--y-true", "y", "--model", "A=A", "--no-open"],
        ["demo", "--preset", "six-row", "--no-open"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert result.stdout.endswith("http://127.0.0.1:8429\n")
    assert events == ["wait", "close"] * 3
    assert calls[0][0] is None and calls[0][1]["port"] == 0
    assert calls[1][0] == table and calls[1][1]["models"] == {"A": "A"}
    assert calls[2][0].height == 6 and calls[2][1]["display_name"] == "six-row"
    assert all(options["no_open"] for _, options in calls)


def test_markdown_escapes_untrusted_labels_but_omits_captured_filter_literals(
    six_row_oracle: pl.DataFrame,
) -> None:
    name = "model | [bad](javascript:bad)\n<script>"
    report = evaluate(six_row_oracle, y_true="y", models={name: "A"}, id_col="id")
    state = SnapshotState(
        active_view="explorer",
        active_model=name,
        matched=0,
        filters=(SearchFilter(text="private_filter_literal"),),
    )
    text = report.model_copy(update={"captured_state": state}).to_markdown()
    assert r"model \| \[bad\]\(javascript:bad\) &lt;script&gt;" in text
    assert "<script>" not in text and "private_filter_literal" not in text
    assert "Captured matches: 0 of 6 rows." in text
