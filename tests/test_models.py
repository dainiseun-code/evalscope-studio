import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from evalscope import EvalConfig, EvaluationReport, evaluate
from evalscope.models import EvalSnapshot, MetricEstimate

EXPECTED_CONFUSIONS = {
    "A": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
    "B": {"TP": 2, "FP": 1, "FN": 1, "TN": 2},
}


def _assert_six_row_confusions(report: EvaluationReport) -> None:
    payload = report.model_dump(mode="json")
    assert payload["schema_version"] == "1.0"
    assert payload["confusions"] == EXPECTED_CONFUSIONS
    assert report.metadata.row_count == 6
    assert report.metadata.model_names == ("A", "B")
    assert list(report.leaderboard) == ["A", "B"]
    for name, accuracy in (("A", 1 / 2), ("B", 2 / 3)):
        estimate = report.leaderboard[name]["accuracy"]
        assert isinstance(estimate, MetricEstimate)
        assert estimate.value == pytest.approx(accuracy)


def test_schema_command_prints_only_report_json_schema() -> None:
    executable = Path(sys.executable).with_name("evalscope")
    result = subprocess.run(
        [str(executable), "schema"], capture_output=True, text=True, check=True, timeout=30
    )
    assert result.stderr == ""
    schema = json.loads(result.stdout)
    assert schema == EvaluationReport.model_json_schema()
    assert schema["properties"]["schema_version"]["default"] == "1.0"


def test_config_defaults_and_large_bootstrap_count() -> None:
    config = EvalConfig()
    assert config.seed == 42
    assert config.bootstrap_rounds == 500
    assert config.interval_level == 0.95
    assert config.calibration_bins == 10
    assert config.min_slice_support == 50
    assert config.min_verification_groups == 30
    assert config.max_slice_depth in (2, 3)
    assert config.fdr == 0.05
    assert config.effective_sample_cap == 200
    assert config.threshold == 0.50
    assert config.costs.model_dump() == {"fp": 1, "fn": 1, "tp": 0, "tn": 0}
    assert config.slice_lens == "overall_error"
    assert EvalConfig(bootstrap_rounds=1200).bootstrap_rounds == 1200
    assert EvalConfig(max_sample_rows=7, no_samples=True).effective_sample_cap == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bootstrap_rounds", 0),
        ("bootstrap_rounds", -1),
        ("calibration_bins", 0),
        ("min_slice_support", 0),
        ("min_verification_groups", 0),
        ("min_verification_groups", -1),
        ("max_sample_rows", -1),
        ("threshold", -0.01),
        ("threshold", 1.01),
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("interval_level", 1.0),
        ("fdr", 0.0),
        ("max_slice_depth", 4),
        ("slice_lens", "nonexistent"),
    ],
)
def test_config_rejects_invalid_fields(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as error:
        EvalConfig.model_validate({field: value})
    assert any(detail["loc"] == (field,) for detail in error.value.errors())


def test_config_rejects_a_model_paired_with_itself() -> None:
    with pytest.raises(ValidationError, match="two distinct"):
        EvalConfig(default_pair=("A", "A"))


def test_default_selection_uses_declared_model_order(six_row_oracle: pl.DataFrame) -> None:
    report = evaluate(six_row_oracle, y_true="y", models={"B": "B", "A": "A"}, id_col="id")
    assert report.metadata.model_names == ("B", "A")
    assert report.config.active_model == "B"
    assert report.config.default_pair == ("B", "A")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), None])
def test_metric_rejects_nonfinite_or_unexplained_missing_value(value: float | None) -> None:
    with pytest.raises(ValidationError):
        MetricEstimate(
            metric_id="accuracy", value=value, unit="fraction", direction="higher", support=6
        )


def test_six_row_report_and_snapshot_round_trip_without_aligned_frame(
    six_row_oracle: pl.DataFrame, tmp_path: Path
) -> None:
    sentinel = "E1_PRIVATE_FEATURE_VALUE_29e407"
    frame = six_row_oracle.with_columns(pl.lit(sentinel).alias("private_feature"))

    report = evaluate(
        frame,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        config=EvalConfig(no_samples=True),
    )
    _assert_six_row_confusions(report)
    assert report.metadata.feature_count == 1
    assert report.privacy.population_total == 6
    assert report.privacy.redacted
    assert report.privacy.sample_cap == 0
    assert report.sample_rows == ()

    path = tmp_path / "report.json"
    report.to_json(path)
    raw_report = path.read_text(encoding="utf-8")
    snapshot = EvalSnapshot(report=report)
    raw_snapshot = snapshot.model_dump_json()
    assert json.loads(raw_snapshot)["schema_version"] == "1.0"

    ids = set(six_row_oracle.get_column("id").to_list())
    for raw in (raw_report, raw_snapshot):
        assert sentinel not in raw
        assert ids.isdisjoint(_string_values(json.loads(raw)))

    rehydrated = EvaluationReport.model_validate_json(raw_report)
    rehydrated_snapshot = EvalSnapshot.model_validate_json(raw_snapshot)
    _assert_six_row_confusions(rehydrated)
    _assert_six_row_confusions(rehydrated_snapshot.report)
    assert rehydrated.model_dump(mode="json") == report.model_dump(mode="json")
    assert rehydrated_snapshot.model_dump(mode="json") == snapshot.model_dump(mode="json")
    assert rehydrated_snapshot.report.model_dump(mode="json") == rehydrated.model_dump(mode="json")

    invalid_report = json.loads(raw_report)
    invalid_report["confusions"]["A"]["tp"] = invalid_report["confusions"]["A"].pop("TP")
    with pytest.raises(ValidationError) as error:
        EvaluationReport.model_validate_json(json.dumps(invalid_report))
    assert ("confusions", "A", "TP") in {issue["loc"] for issue in error.value.errors()}


def _string_values(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        return set(value).union(*(_string_values(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(_string_values(child) for child in value))
    return set()


def test_explicit_string_positive_label_preserves_encoding(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns(
        pl.when(pl.col("y") == 1).then(pl.lit("alpha")).otherwise(pl.lit("zulu")).alias("y")
    )
    report = evaluate(
        frame, y_true="y", models={"A": "A", "B": "B"}, id_col="id", pos_label="alpha"
    )
    _assert_six_row_confusions(report)
    assert report.metadata.pos_label == "alpha"
    assert report.metadata.label_mapping.positive == "alpha"
    assert report.metadata.label_mapping.negative == "zulu"


def test_pair_comparison_reverses_the_discordant_quadrants(
    six_row_oracle: pl.DataFrame,
) -> None:
    report = evaluate(six_row_oracle, y_true="y", models={"A": "A", "B": "B"}, id_col="id")
    forward = report.compare("A", "B")
    reverse = report.compare("B", "A")
    assert (forward.model_a, forward.model_b) == ("A", "B")
    assert (reverse.model_a, reverse.model_b) == ("B", "A")
    assert forward.quadrants == {
        "both_right": 2,
        "both_wrong": 1,
        "only_a_right": 1,
        "only_b_right": 2,
    }
    assert reverse.quadrants == {
        "both_right": 2,
        "both_wrong": 1,
        "only_a_right": 2,
        "only_b_right": 1,
    }
    offline = EvaluationReport.model_validate_json(report.model_dump_json())
    captured = {(item.model_a, item.model_b): item for item in report.comparisons}
    for a, b in (("A", "B"), ("B", "A")):
        comparison = offline.compare(a, b)
        if (a, b) in captured:
            assert comparison == captured[(a, b)]
        else:
            assert comparison.quadrants is None
            assert comparison.reason


def test_hard_predictions_expose_unavailable_probability_metric(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns((pl.col("A") >= 0.50).cast(pl.Int64).alias("A"))
    report = evaluate(frame, y_true="y", models={"A": "A", "B": "B"}, id_col="id")
    _assert_six_row_confusions(report)

    hard_auc = report.leaderboard["A"]["roc_auc"]
    prob_auc = report.leaderboard["B"]["roc_auc"]
    assert prob_auc.value == pytest.approx(7 / 9)
    assert report.operating_points["A"].method == "hard_label"
    assert report.operating_points["A"].threshold is None
    assert report.operating_points["B"].threshold == 0.50
    assert hard_auc.value is None
    assert hard_auc.reason is not None
    assert "hard" in hard_auc.reason.lower()
    assert "probab" in hard_auc.reason.lower()
    assert json.loads(hard_auc.model_dump_json())["value"] is None
