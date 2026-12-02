"""E2 acceptance tests for alignment, input validation, and setup metadata."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from evalscope import evaluate
from evalscope.inspection import inspect_dataset
from evalscope.loader import load_dataset

_CONFUSIONS = {
    "A": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
    "B": {
        "TP": 2,
        "FP": 1,
        "FN": 1,
        "TN": 2,
    },
}


def _joined_base(oracle: pl.DataFrame) -> pl.DataFrame:
    # Both prediction files have a "score" column. Neither may replace this base feature.
    return oracle.select("id", "y").with_columns(
        pl.Series("score", [10, 35, None, 40, 20, 50]),
        pl.Series("__evalscope_row_ordinal", [111, 222, 333, 444, 555, 666]),
    )


def _predictions(oracle: pl.DataFrame, model: str) -> pl.DataFrame:
    return oracle.select("id", pl.col(model).alias("score"))


def _assert_count(message: str, kind: str, count: int) -> None:
    number = rf"\b{count}\b"
    word = rf"\b{kind}\w*\b"
    assert re.search(rf"{word}[^\d\n]*{number}|{number}[^\d,;\n]*{word}", message, re.I), message


def test_join_matches_ids_not_positions_and_preserves_declared_order(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    oracle = six_row_oracle
    base = _joined_base(oracle)
    base_path = tmp_path / "base.parquet"
    base.write_parquet(base_path)
    inputs = {"A": tmp_path / "first:predictions.csv", "B": tmp_path / "second.parquet"}
    _predictions(oracle, "A").reverse().write_csv(inputs["A"])
    _predictions(oracle, "B").sort("score").write_parquet(inputs["B"])

    specs = {"A": f"{inputs['A']}:score:prob", "B": (inputs["B"], "score")}
    ds = load_dataset(base=base_path, model_files=specs, y_true="y", id_col="id")
    assert_frame_equal(ds.frame.select(base.columns), base)
    assert tuple(ds.features) == ("score", "__evalscope_row_ordinal")
    assert ds.metadata.model_names == ("A", "B")
    assert ds.metadata.row_count == 6
    assert list(ds.ordinals) == list(range(6))
    assert list(ds.y) == oracle["y"].to_list()
    for model in specs:
        np.testing.assert_array_equal(ds.scores[model], oracle[model].to_numpy())

    initial = evaluate(base=base_path, model_files=specs, y_true="y", id_col="id")
    changed = {
        "B": (_predictions(oracle, "B").reverse(), "score:prob"),
        "A": (_predictions(oracle, "A").sort("score"), "score"),
    }
    reordered = load_dataset(base=base, model_files=changed, y_true="y", id_col="id")
    assert_frame_equal(reordered.frame.select(base.columns), base)
    for model in changed:
        np.testing.assert_array_equal(reordered.scores[model], ds.scores[model])
    reversed_report = evaluate(base=base, model_files=changed, y_true="y", id_col="id")
    assert initial.confusions == reversed_report.confusions == _CONFUSIONS
    assert initial.leaderboard == reversed_report.leaderboard
    assert reversed_report.metadata.model_names == ("B", "A")
    assert tuple(reversed_report.leaderboard) == ("B", "A")
    assert reversed_report.config.default_pair == ("B", "A")


def test_csv_join_preserves_distinct_padded_ids(tmp_path: Path) -> None:
    base = tmp_path / "labels.csv"
    prediction = tmp_path / "scores.csv"
    base.write_text("id,y,feature\n001,1,10\n1,0,20\n010,1,30\n", encoding="utf-8")
    prediction.write_text("id,score\n010,0.8\n1,0.1\n001,0.7\n", encoding="utf-8")
    args = {
        "base": base,
        "model_files": {"A": f"{prediction}:score"},
        "y_true": "y",
        "id_col": "id",
    }
    ds = load_dataset(**args)
    assert ds.frame.schema["id"] == pl.String
    assert ds.frame["id"].to_list() == ["001", "1", "010"]
    np.testing.assert_array_equal(ds.scores["A"], [0.7, 0.1, 0.8])
    assert evaluate(**args).confusions["A"] == {"TP": 2, "FP": 0, "FN": 0, "TN": 1}


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["r1", "r2", "r3", "r4"], {"missing": 2}),
        (["r1", "r2", "r3", "r4", "r5", "r6", "r7"], {"extra": 1}),
        (["r1", "r2", "r3", "r4", "r7", "r8", "r9"], {"missing": 2, "extra": 3}),
        (["r1", "r1", "r2", "r3", "r4", "r5", "r6"], {"duplicate": 1}),
        (["r1", "r2", "r3", "r4", "r5", "r6", None], {"null": 1}),
    ],
)
def test_join_rejects_invalid_prediction_keys_with_counts(
    six_row_oracle: pl.DataFrame,
    keys: list[str | None],
    expected: dict[str, int],
) -> None:
    predictions = pl.DataFrame({"id": keys, "score": [0.6] * len(keys)})
    with pytest.raises(ValueError) as error:
        load_dataset(
            base=six_row_oracle.select("id", "y"),
            model_files={"candidate": (predictions, "score")},
            y_true="y",
            id_col="id",
        )
    for kind, count in expected.items():
        _assert_count(str(error.value), kind, count)


@pytest.mark.parametrize(("other_id", "problem"), [("r1", "duplicate"), (None, "null")])
def test_explicit_base_ids_must_be_unique_and_non_null(
    six_row_oracle: pl.DataFrame,
    other_id: str | None,
    problem: str,
) -> None:
    base = six_row_oracle.with_columns(pl.Series("id", ["r1", other_id, "r3", "r4", "r5", "r6"]))
    with pytest.raises(ValueError, match=problem):
        load_dataset(base, y_true="y", models={"A": "A"}, id_col="id")
    with pytest.raises(ValueError, match=problem):
        load_dataset(
            base=base.select("id", "y"),
            model_files={"A": (_predictions(six_row_oracle, "A"), "score")},
            y_true="y",
            id_col="id",
        )


def test_join_does_not_coerce_string_ids_to_numbers() -> None:
    base = pl.DataFrame({"id": ["001", "1"], "y": [1, 0]})
    prediction = pl.DataFrame({"id": [1, 2], "score": [0.7, 0.2]})
    with pytest.raises(ValueError, match=r"(?i)type|incompatib|dtype"):
        load_dataset(base=base, model_files={"A": (prediction, "score")}, y_true="y", id_col="id")


def test_join_does_not_match_large_integer_to_rounded_float_id() -> None:
    key = 2**53 + 1
    base = pl.DataFrame({"id": [key], "y": [1]})
    prediction = pl.DataFrame({"id": [float(key)], "score": [0.7]})
    with pytest.raises(ValueError, match=r"(?i)type|incompatib|dtype|missing|loss"):
        load_dataset(base=base, model_files={"A": (prediction, "score")}, y_true="y", id_col="id")


@pytest.mark.parametrize(
    "options",
    [
        {"id_col": "y"},
        {"id_col": "id", "models": {"A": "id"}},
        {"models": {"A": "y"}},
        {"id_col": "id", "group_col": "id"},
        {"group_col": "A"},
        {"time_col": "A"},
        {"group_col": "id", "time_col": "id"},
    ],
)
def test_role_collisions_are_rejected(
    six_row_oracle: pl.DataFrame,
    options: dict[str, object],
) -> None:
    kwargs = {"models": {"A": "A"}} | options
    with pytest.raises(ValueError, match=r"(?i)role|both|conflict"):
        load_dataset(six_row_oracle, y_true="y", **kwargs)


def test_mapping_excludes_roles_and_preserves_rows_with_invalid_times(
    six_row_oracle: pl.DataFrame,
) -> None:
    groups = ["g1", "g1", "g2", "g3", "g3", "g4"]
    feature = [1, None, 3, 4, None, 6]
    frame = six_row_oracle.with_columns(
        pl.Series("group", groups),
        pl.Series(
            "time",
            [
                "2025-01-02T12:00:00+02:00",
                "bad time",
                "2025-01-02T10:00:00Z",
                None,
                "2025-01-03T10:00:00Z",
                "2025-01-04T10:00:00Z",
            ],
        ),
        pl.Series("feature", feature),
        pl.lit("not a feature").alias("omit1"),
        pl.lit(999).alias("omit2"),
    )
    args = {
        "y_true": "y",
        "models": {"A": "A", "B": "B"},
        "id_col": "id",
        "group_col": "group",
        "time_col": "time",
        "exclude_cols": ["omit1", "omit2"],
    }
    ds = load_dataset(frame, **args)
    assert ds.metadata.row_count == 6
    assert ds.metadata.feature_count == 1
    assert tuple(ds.features) == ("feature",)
    assert ds.frame["feature"].to_list() == feature
    assert ds.frame["id"].to_list() == six_row_oracle["id"].to_list()
    assert {
        column.name: column.roles for column in ds.metadata.columns if column.name in frame.columns
    } == {
        "id": ("id",),
        "y": ("truth",),
        "A": ("prediction",),
        "B": ("prediction",),
        "group": ("group",),
        "time": ("time",),
        "feature": ("feature",),
        "omit1": ("excluded",),
        "omit2": ("excluded",),
    }
    assert ds.frame["group"].to_list() == groups
    assert ds.groups is not None
    for left in range(len(groups)):
        for right in range(len(groups)):
            assert (ds.groups[left] == ds.groups[right]) == (groups[left] == groups[right])
    ts = datetime(2025, 1, 2, 10, tzinfo=UTC)
    assert list(ds.times) == [
        ts,
        None,
        ts,
        None,
        datetime(2025, 1, 3, 10, tzinfo=UTC),
        datetime(2025, 1, 4, 10, tzinfo=UTC),
    ]
    assert any("time" in message.lower() and "2" in message for message in ds.metadata.warnings)
    assert evaluate(frame, **args).confusions == _CONFUSIONS


def test_missing_cluster_ids_do_not_fall_back_to_row_groups(six_row_oracle: pl.DataFrame) -> None:
    frame = six_row_oracle.with_columns(pl.Series("cluster", ["g", "g", None, "h", "i", "i"]))
    with pytest.raises(ValueError) as error:
        load_dataset(frame, y_true="y", models={"A": "A"}, group_col="cluster")
    message = str(error.value).lower()
    assert "cluster" in message
    assert "null" in message or "missing" in message
    assert "group" in message


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"models": {}}, r"(?i)model"),
        ({"models": {"A": "missing"}}, r"(?i)missing"),
        ({"models": {"A": "A"}, "base": "unused.csv"}, r"(?i)base|source|mode"),
        (
            {"models": {"A": "A"}, "model_files": {"A": "irrelevant.csv:score"}},
            r"(?i)source|mode|model.files",
        ),
    ],
)
def test_one_table_rejects_invalid_source_specifications(
    six_row_oracle: pl.DataFrame,
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        load_dataset(six_row_oracle, y_true="y", **kwargs)


def test_join_requires_explicit_id(six_row_oracle: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match=r"(?i)id.col|explicit id"):
        load_dataset(
            base=six_row_oracle.select("id", "y"),
            model_files={"A": (_predictions(six_row_oracle, "A"), "score")},
            y_true="y",
        )


@pytest.mark.parametrize(
    ("labels", "positive", "message"),
    [
        ([], None, r"(?i)row|empty"),
        ([0, None], None, r"(?i)truth|label|null"),
        ([0, 1, 2], None, r"(?i)binary|class"),
        (["0", "1", "unexpected"], None, r"(?i)binary|class"),
        (["no", "yes"], None, r"(?i)pos.label"),
        (["no", "yes"], "unknown", r"(?i)pos.label"),
        ([1, 2], "2", r"(?i)pos.label|type"),
        ([False, True], 1, r"(?i)pos.label|type"),
    ],
)
def test_truth_rejects_invalid_labels_or_nonmatching_positive(
    labels: list[object],
    positive: object,
    message: str,
) -> None:
    frame = pl.DataFrame({"y": labels, "p": [0.6] * len(labels)})
    with pytest.raises(ValueError, match=message):
        load_dataset(frame, y_true="y", models={"A": "p"}, pos_label=positive)


@pytest.mark.parametrize(
    ("labels", "positive", "negative"),
    [([False, True, True, False], True, False), ([9, 2, 2, 9], 2, 9)],
)
def test_truth_preserves_typed_encoding_without_explicit_row_ids(
    labels: list[int | bool],
    positive: int | bool,
    negative: int | bool,
) -> None:
    frame = pl.DataFrame({"y": labels, "p": [0.1, 0.7, 0.8, 0.4]})
    ds = load_dataset(frame, y_true="y", models={"A": "p"}, pos_label=positive)
    assert list(ds.y) == [0, 1, 1, 0]
    assert list(ds.ordinals) == [0, 1, 2, 3]
    assert ds.metadata.id_col is None
    got = ds.metadata.label_mapping
    assert (got.positive, got.negative) == (positive, negative)
    assert type(got.positive) is type(positive)
    assert type(got.negative) is type(negative)


@pytest.mark.parametrize("truth", [0, 1])
def test_one_class_input_keeps_counts_and_explains_unavailable_auc(truth: int) -> None:
    frame = pl.DataFrame({"y": [truth] * 3, "p": [0.1, 0.5, 0.9]})
    report = evaluate(frame, y_true="y", models={"A": "p"})
    assert report.metadata.label_mapping.positive == 1
    assert report.metadata.label_mapping.negative == 0
    assert report.confusions["A"] == (
        {"TP": 0, "FP": 2, "FN": 0, "TN": 1} if truth == 0 else {"TP": 2, "FP": 0, "FN": 1, "TN": 0}
    )
    auc = report.leaderboard["A"]["roc_auc"]
    assert auc.value is None
    assert auc.reason and "class" in auc.reason.lower()


def test_bad_scores_after_inspection_window_are_not_dropped_or_clipped(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {"y": [0, 1] * 53, "late_score": [0.6] * 102 + [1.1, -0.01, None, float("inf")]}
    )
    path = tmp_path / "late.csv"
    frame.write_csv(path)
    with pytest.raises(ValueError) as error:
        load_dataset(path, y_true="y", models={"candidate": "late_score"})
    message = str(error.value)
    assert "candidate" in message and "late_score" in message
    assert re.search(r"\b4\b", message)


@pytest.mark.parametrize("bad_values", [[0.2, float("nan")], ["0.2", "bad"]])
def test_nan_and_unmappable_prediction_values_are_rejected(bad_values: list[object]) -> None:
    frame = pl.DataFrame({"y": [0, 1], "score": bad_values})
    with pytest.raises(ValueError) as error:
        load_dataset(frame, y_true="y", models={"A": "score"})
    assert "A" in str(error.value)
    assert "score" in str(error.value)


def test_score_kind_inference_and_explicit_overrides() -> None:
    frame = pl.DataFrame(
        {
            "y": [0, 1, 0, 1],
            "bits": [0, 1, 1, 1],
            "binary": [False, True, False, True],
            "score": [0.0, 0.7, 0.1, 1.0],
            "forced": [0, 1, 1, 1],
        },
    )
    models = {"I": "bits:hard", "H": "binary", "P": "score", "F": "forced:prob"}
    ds = load_dataset(frame, y_true="y", models=models)
    assert {model.name: model.kind for model in ds.metadata.models} == {
        "I": "hard",
        "H": "hard",
        "P": "prob",
        "F": "prob",
    }
    report = evaluate(frame, y_true="y", models=models)
    assert report.confusions["I"] == report.confusions["F"]
    assert report.leaderboard["I"]["roc_auc"].value is None
    assert report.leaderboard["F"]["roc_auc"].value == pytest.approx(3 / 4)
    assert report.leaderboard["P"]["roc_auc"].value == pytest.approx(1.0)
    with pytest.raises(ValueError) as error:
        load_dataset(frame, y_true="y", models={"H": "score:hard"})
    message = str(error.value)
    assert "H" in message and "score" in message
    assert re.search(r"\b2\b", message)


def test_csv_parquet_polars_and_pandas_load_equivalently(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
) -> None:
    source = six_row_oracle.with_columns(
        pl.Series("feature", ["low", None, "low", "high", "high", None]),
    )
    csv = tmp_path / "source.csv"
    parquet = tmp_path / "source.parquet"
    source.write_csv(csv)
    source.write_parquet(parquet)
    kwargs = {"y_true": "y", "models": {"A": "A", "B": "B"}, "id_col": "id"}
    polars_report = evaluate(source, **kwargs)
    for variant in (csv, parquet, source.to_pandas()):
        ds = load_dataset(variant, **kwargs)
        assert_frame_equal(ds.frame.select(source.columns), source)
        assert list(ds.y) == source["y"].to_list()
        assert tuple(ds.features) == ("feature",)
        report = evaluate(variant, **kwargs)
        assert report.confusions == polars_report.confusions == _CONFUSIONS
        assert report.leaderboard == polars_report.leaderboard


@pytest.mark.parametrize("from_path", [False, True])
def test_inspection_suggests_mappings_from_first_100_rows_with_caveat(
    tmp_path: Path,
    from_path: bool,
) -> None:
    frame = pl.DataFrame(
        {
            "record_id": [f"r{i:03}" for i in range(101)],
            "target": [0] * 100 + [1],
            "probability": [0.13, 0.84] * 50 + [5.1],
            "date": ["2025-02-04"] * 101,
        },
    )
    path = tmp_path / "inspect.csv"
    if from_path:
        frame.write_csv(path)
    inspected = inspect_dataset(path if from_path else frame)
    assert inspected.sample_rows == 100
    assert inspected.columns == tuple(frame.columns)
    assert inspected.suggestions
    for suggestion in inspected.suggestions:
        assert suggestion.column in frame.columns
        assert suggestion.reason.strip()
    roles = {(item.column, item.role) for item in inspected.suggestions}
    assert {
        ("record_id", "id"),
        ("probability", "prediction"),
        ("date", "time"),
        ("target", "truth"),
    } <= roles
    assert any(
        re.search(r"(?i)sample|first 100|rare positive", text) for text in inspected.warnings
    )


@pytest.mark.parametrize(
    ("input_status", "expected"),
    [
        ("pass", "pass"),
        ("warn", "warn"),
        ("fail", "fail"),
        (None, None),
        ("unknown-version", "unavailable"),
        ("malformed", "unavailable"),
        ("missing-file", "unavailable"),
        ("invalid-status", "unavailable"),
        ("invalid-counts", "unavailable"),
    ],
)
def test_upstream_badge_is_only_a_projection_and_never_overrides_provenance(
    six_row_oracle: pl.DataFrame,
    tmp_path: Path,
    input_status: str | None,
    expected: str | None,
) -> None:
    upstream = tmp_path / "upstream.json"
    secret = "OFFENDING_RECORD_NOT_FOR_EVALSCOPE"
    counts = {"confirmed_violation": 1, "potential_risk": 2, "not_run": 3, "passed": 6}
    if input_status == "malformed":
        upstream.write_text("{ this is bad JSON", encoding="utf-8")
    elif input_status not in (None, "missing-file"):
        upstream.write_text(
            json.dumps(
                {
                    "schema_version": "12.0" if input_status == "unknown-version" else "1.1",
                    "metadata": {"tool_version": "1.2.3", "private": secret},
                    "verdict": {
                        "status": input_status
                        if input_status in ("pass", "warn", "fail")
                        else "wat"
                        if input_status == "invalid-status"
                        else "pass",
                        "counts": counts | {"passed": -1}
                        if input_status == "invalid-counts"
                        else counts,
                    },
                    "findings": [{"records": [secret]}],
                }
            ),
            encoding="utf-8",
        )
    kwargs = {"y_true": "y", "models": {"A": "A", "B": "B"}, "id_col": "id"}
    if input_status is not None:
        kwargs["splitlint_report"] = upstream
    ds = load_dataset(six_row_oracle, **kwargs)
    report = evaluate(six_row_oracle, **kwargs)
    assert report.confusions == _CONFUSIONS
    assert re.search(r"(?i)held.out", report.metadata.provenance_note)
    assert secret not in report.model_dump_json()
    badge = report.metadata.upstream
    assert ds.metadata.upstream == badge
    if expected is None:
        assert badge is None
    else:
        assert badge is not None
        assert badge.status == expected
        if expected == "unavailable":
            assert badge.reason
        else:
            assert badge.schema_version == "1.1"
            assert badge.tool_version == "1.2.3"
            assert badge.counts == counts


def test_csv_group_keys_keep_leading_zeros_distinct(tmp_path: Path) -> None:
    path = tmp_path / "groups.csv"
    path.write_text("y,score,cluster\n0,0.2,001\n1,0.8,1\n1,0.7,001\n", encoding="utf-8")

    ds = load_dataset(path, y_true="y", models={"A": "score"}, group_col="cluster")

    assert ds.frame["cluster"].to_list() == ["001", "1", "001"]
    assert ds.groups is not None
    assert ds.groups[0] != ds.groups[1]
    assert ds.groups[0] == ds.groups[2]


def test_temporal_group_keys_keep_distinct_nanoseconds() -> None:
    timestamps = pl.Series("cluster", [1, 2, 1], dtype=pl.Int64).cast(pl.Datetime("ns"))
    frame = pl.DataFrame({"y": [0, 1, 1], "score": [0.2, 0.8, 0.7], "cluster": timestamps})

    ds = load_dataset(frame, y_true="y", models={"A": "score"}, group_col="cluster")

    assert ds.frame["cluster"].to_physical().to_list() == [1, 2, 1]
    assert ds.groups is not None
    assert ds.groups[0] != ds.groups[1]
    assert ds.groups[0] == ds.groups[2]


def test_csv_mixed_score_column_counts_only_unparseable_row(tmp_path: Path) -> None:
    path = tmp_path / "mixed_scores.csv"
    path.write_text("y,score\n" + "0,0.2\n1,0.2\n" * 60 + "1,oops\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_dataset(path, y_true="y", models={"candidate": "score"})

    message = str(error.value)
    assert "candidate" in message and "score" in message
    assert re.search(r"\b1\s+(?:bad\s+|invalid\s+)?rows?\b", message, re.I), message
    assert not re.search(r"\b121\b", message), message
