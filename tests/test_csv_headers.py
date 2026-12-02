"""CSV roles must match the original RFC-quoted header, not parser escapes."""

import csv
from pathlib import Path

import pytest

from evalscope.inspection import inspect_dataset
from evalscope.loader import load_dataset

ID = 'case "id"'
GROUP = 'cluster "key"'
SCORE = 'model "score"'
NOTES = 'notes "and quotes", with comma'
MULTILINE = 'remarks\n"second line"'


def _write(path: Path, records: list[list[str | int | float]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(records)


def test_inspect_and_load_preserve_original_headers_and_mapped_string_keys(tmp_path: Path) -> None:
    path = tmp_path / "observations[approved].csv"
    columns = [ID, "y", SCORE, NOTES, GROUP, MULTILINE]
    note = 'A comma, a quote: "yes", and a newline\nremain intact'
    _write(
        path,
        [
            columns,
            ["001", 0, 0.1, note, "007", "first"],
            ["1", 1, 0.9, "plain", "7", "second"],
        ],
    )

    preview = inspect_dataset(path)
    assert preview.columns == tuple(columns)
    assert list(preview.preview[0]) == columns
    assert preview.preview[0][ID] == "001"
    assert preview.preview[0][NOTES] == note

    data = load_dataset(path, y_true="y", models={"A": SCORE}, id_col=ID, group_col=GROUP)
    assert data.frame.columns == columns
    assert data.frame[ID].to_list() == ["001", "1"]
    assert data.frame[GROUP].to_list() == ["007", "7"]
    assert data.frame[NOTES].to_list() == [note, "plain"]
    assert data.frame[MULTILINE].to_list() == ["first", "second"]
    assert data.scores["A"].tolist() == [0.1, 0.9]
    assert data.features == (NOTES, MULTILINE)


def test_quoted_keys_join_csv_sources_without_numeric_coercion(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    predictions = tmp_path / "predictions.csv"
    _write(labels, [[ID, "y", NOTES], ["001", 0, "zero"], ["1", 1, "one"]])
    _write(predictions, [[ID, SCORE], ["1", 0.9], ["001", 0.2]])

    data = load_dataset(
        base=labels,
        model_files={"A": (predictions, f"{SCORE}:prob")},
        id_col=ID,
        y_true="y",
    )
    assert data.frame[ID].to_list() == ["001", "1"]
    assert data.scores["A"].tolist() == [0.2, 0.9]
    assert tuple(data.model_schemas["A"]) == (ID, SCORE)
    assert data.metadata.id_col == ID
    assert data.metadata.models[0].column == SCORE


def test_duplicate_decoded_headers_are_rejected_consistently(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.csv"
    _write(path, [[ID, "y", SCORE, ID], ["001", 0, 0.2, "001"]])

    with pytest.raises(ValueError, match="duplicate column names"):
        inspect_dataset(path)
    with pytest.raises(ValueError, match="duplicate column names"):
        load_dataset(path, y_true="y", models={"A": SCORE}, id_col=ID)
