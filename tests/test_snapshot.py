"""Public snapshot projection and artifact assertions, independent of Chromium."""

from pathlib import Path

import polars as pl
import pytest
from browser_support import artifact_size, embedded_snapshot

from evalscope import EvalConfig, EvaluationReport
from evalscope.config import Costs
from evalscope.evaluation import analyze_context, prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.thresholds import default_point, prepare_scores, solve
from evalscope.models import DisagreementFilter, EvalSnapshot, SearchFilter
from evalscope.server.capture import capture_report

_ONLY_A = DisagreementFilter(a="A", b="B", quadrant="only_a_right")
_PRIVATE_ID = "UNIQUE_RECORD_E7_1d9b2a_</script>"


def _dataset(frame: pl.DataFrame):
    return load_dataset(frame, y_true="y", models={"A": "A", "B": "B"}, id_col="id")


def _write_artifacts(report: EvaluationReport, tmp_path: Path, name: str):
    html, js = (tmp_path / f"{name}.{suffix}" for suffix in ("html", "json"))
    report.to_html(html)
    report.to_json(js)
    source = html.read_text(encoding="utf-8")
    raw, envelope = embedded_snapshot(source)
    typed = EvalSnapshot.model_validate_json(raw)
    json_report = EvaluationReport.model_validate_json(js.read_bytes())
    assert typed.report.model_dump(mode="json") == json_report.model_dump(mode="json")
    return html, js, source, raw, envelope


def test_snapshot_captures_off_grid_point_cohort_sort_and_paired_inference(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    data = _dataset(six_row_oracle.with_columns(pl.Series("amount", [6, 2, 3, None, 5, 1])))
    point = default_point("A", "prob", 0.851, Costs(fn=5))
    config = EvalConfig(seed=11, costs=Costs(fn=5), max_sample_rows=6)
    ctx = prepare_context(data, config, {"A": point})
    independent = analyze_context(ctx)
    report = capture_report(
        ctx,
        model="A",
        pair=("A", "B"),
        active_view="comparison",
        filters=(_ONLY_A,),
        sort_by="id",
        descending=True,
    )
    html, _, _, raw, snapshot = _write_artifacts(report, tmp_path, "off-grid")
    state = snapshot["state"]
    assert state == snapshot["report"]["captured_state"]
    assert (state["active_model"], state["pair"], state["active_view"]) == (
        "A",
        ["A", "B"],
        "comparison",
    )
    assert state["filters"] == [_ONLY_A.model_dump(mode="json")]
    assert state["matched"] == 1 and state["sort_by"] == "id" and state["descending"]
    assert state["operating_points"]["A"]["threshold"] == 0.851
    assert state["operating_points"]["A"]["costs"]["fn"] == 5
    assert report.confusions["A"] == {"TP": 1, "FP": 0, "FN": 2, "TN": 3}
    assert not any(row.threshold == 0.851 for row in report.sweeps["A"])
    captured = report.compare("A", "B")
    live = independent.compare("A", "B")
    assert (
        captured.quadrants
        == live.quadrants
        == {
            "both_right": 3,
            "only_a_right": 1,
            "only_b_right": 1,
            "both_wrong": 1,
        }
    )
    for metric in ("roc_auc", "average_precision", "brier", "log_loss", "expected_cost", "f1"):
        assert captured.deltas[metric] == live.deltas[metric]
        assert captured.deltas[metric].interval is not None
        assert captured.deltas[metric].interval.valid_draws == 500
    assert captured.deltas["f1"].value == pytest.approx(1 / 6)
    (selected,) = [c for c in report.cohorts if c.filters == (_ONLY_A,)]
    assert selected.total == 1
    assert [report.sample_rows[i]["id"] for i in selected.sample_indices] == ["r5"]
    assert selected.polars_code and selected.pandas_code
    (amount,) = [d for d in selected.distributions if d["column"] == "amount"]
    assert sum(b["overall"] for b in amount["bins"]) == 6
    assert sum(b["selected"] for b in amount["bins"]) == 1
    on_disk, gzipped = artifact_size(html)
    assert 0 < gzipped < on_disk
    assert len(raw.encode()) < on_disk


@pytest.mark.parametrize("mode", ["no_samples", "zero_cap"])
def test_redaction_omits_private_ids_from_entire_artifacts_without_broadening(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
    mode: str,
) -> None:
    frame = six_row_oracle.with_columns(
        pl.when(pl.col("id") == "r5").then(pl.lit(_PRIVATE_ID)).otherwise(pl.col("id")).alias("id"),
        pl.Series("segment", ["cold", "warm", "cold", None, "warm", "cold"]),
    )
    search = SearchFilter(text=_PRIVATE_ID, columns=("id",))
    cfg = EvalConfig(max_sample_rows=0) if mode == "zero_cap" else EvalConfig(no_samples=True)
    report = capture_report(
        prepare_context(_dataset(frame), cfg),
        model="A",
        pair=("A", "B"),
        filters=(search,),
        active_view="comparison",
    )
    _, json_path, source, raw, envelope = _write_artifacts(report, tmp_path, mode)
    sentinel = _PRIVATE_ID.split("_</script>")[0]
    assert all(
        sentinel not in text for text in (source, raw, json_path.read_text(encoding="utf-8"))
    )
    payload = envelope["report"]
    assert payload["privacy"] == {"population_total": 6, "sample_cap": 0, "redacted": True}
    assert payload["sample_rows"] == []
    assert envelope["state"]["matched"] == 1
    assert envelope["state"]["filters"] == [{"kind": "redacted", "label": "Filter redacted"}]
    (chosen,) = [c for c in payload["cohorts"] if c["filters"] == envelope["state"]["filters"]]
    assert chosen["total"] == 1 and chosen["sample_indices"] == []
    assert not chosen["polars_code"] and not chosen["pandas_code"]
    assert all(not cohort["sample_indices"] for cohort in payload["cohorts"])
    (distribution,) = [d for d in chosen["distributions"] if d["column"] == "segment"]
    assert sum(b["overall"] for b in distribution["bins"]) == 6
    assert sum(b["selected"] for b in distribution["bins"]) == 1
    for pair in payload["comparisons"]:
        assert pair["scatter"] == []
        assert sum(map(sum, pair["score_bins"]["counts"])) == 6
        assert sum(pair["delta_histogram"]["counts"]) == 6

    if mode == "no_samples":  # non-redacted control proves the ID actually reaches all surfaces
        public = capture_report(
            prepare_context(_dataset(frame), EvalConfig(max_sample_rows=6)),
            filters=(search,),
            active_view="comparison",
        )
        _, path, public_source, public_raw, public_envelope = _write_artifacts(
            public, tmp_path, "public"
        )
        assert sentinel in public_source and sentinel in path.read_text(encoding="utf-8")
        assert _PRIVATE_ID not in public_source  # no literal script close in the HTML payload
        assert "\\u003c/script>" in public_raw
        assert any(row["id"] == _PRIVATE_ID for row in public_envelope["report"]["sample_rows"])
        assert public_envelope["state"]["filters"][0]["text"] == _PRIVATE_ID
        assert public_envelope["state"]["matched"] == 1


def test_single_global_sample_cap_is_deterministic_and_preserves_capacity_boundary(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    frame = six_row_oracle.with_columns(pl.Series("A", [0.9, 0.7, 0.7, 0.1, 0.2, 0.3]))
    data = _dataset(frame)
    capacity = solve(
        "A",
        prepare_scores(data.y, data.scores["A"], data.ordinals),
        "top_k",
        capacity_percent=34,
    ).point
    assert capacity is not None
    ctx = prepare_context(data, EvalConfig(max_sample_rows=2), {"A": capacity})
    first = capture_report(ctx, filters=(_ONLY_A,))
    second = capture_report(ctx, filters=(_ONLY_A,))
    assert first.model_dump_json() == second.model_dump_json()
    assert len(first.sample_rows) == len({row["id"] for row in first.sample_rows}) == 2
    assert {row["id"] for row in first.sample_rows} <= set(frame["id"].to_list())
    assert all(i < 2 for cohort in first.cohorts for i in cohort.sample_indices)
    _, _, _, _, payload = _write_artifacts(first, tmp_path, "capacity")
    point = payload["report"]["operating_points"]["A"]
    assert point["method"] == "capacity" and point["capacity_rows"] == 2
    assert point["threshold"] is None and point["cutoff"] == 0.7 and point["tie_ordinal"] == 1
    assert payload["report"]["confusions"]["A"] == {"TP": 2, "FP": 0, "FN": 1, "TN": 3}
