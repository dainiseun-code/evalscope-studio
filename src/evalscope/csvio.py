"""Read authoritative CSV column names while Polars parses the data rows."""

import csv
from collections.abc import Iterable
from pathlib import Path

import polars as pl


def csv_columns(path: Path) -> list[str]:
    """Parse just the first RFC-quoted record, preserving literal header characters."""
    try:
        with path.open("rb") as stream:
            lines = (
                line.decode("utf-8" if index else "utf-8-sig") for index, line in enumerate(stream)
            )
            names = next((row for row in csv.reader(lines, strict=True) if row), None)
    except (csv.Error, UnicodeDecodeError) as error:
        raise ValueError("The CSV header is not valid UTF-8 CSV.") from error
    if names is None:
        raise ValueError("The CSV has no header.")
    if len(set(names)) != len(names):
        raise ValueError("The CSV header contains duplicate column names.")
    return names


def scan_csv_path(
    path: Path, *, string_columns: Iterable[str] = (), infer_schema: bool = True
) -> pl.LazyFrame:
    """Bind string overrides to the decoded columns before reading any data rows."""
    names = csv_columns(path)
    keys = set(names).intersection(string_columns)
    return pl.scan_csv(
        path,
        new_columns=names,
        schema_overrides={column: pl.String for column in keys},
        infer_schema=infer_schema,
        infer_schema_length=None,
        glob=False,
    )
