"""Provisional suggestions on a bounded preview, never a substitute for validation."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import Field, JsonValue

from .config import Contract
from .csvio import scan_csv_path
from .models import PathInput


class Suggestion(Contract):
    column: str
    role: Literal["truth", "prediction", "id", "time"]
    reason: str


class InspectResult(Contract):
    display_name: str
    columns: tuple[str, ...]
    dtypes: dict[str, str]
    sample_rows: int = Field(ge=0, le=100)
    preview: tuple[dict[str, JsonValue], ...]
    suggestions: tuple[Suggestion, ...]
    warnings: tuple[str, ...]
    upload_handle: str | None = None


def _preview(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def inspect_dataset(data: pl.DataFrame | PathInput) -> InspectResult:
    if isinstance(data, pl.DataFrame):
        frame = data.head(100)
        name = "Evaluation dataset"
    else:
        path = Path(data)
        name = path.name
        if path.suffix.lower() == ".csv":
            # No lossy inference for ID-like strings; n_rows also bounds file parsing.
            frame = scan_csv_path(path, infer_schema=False).head(100).collect()
        elif path.suffix.lower() == ".parquet":
            frame = pl.read_parquet(path, n_rows=100)
        else:
            raise ValueError("Choose a CSV or Parquet file.")
    hints: list[Suggestion] = []
    for col in frame.columns:
        series = frame[col].drop_nulls()
        if not len(series):
            continue
        label = col.casefold()
        try:
            values = series.cast(pl.Float64, strict=False)
            numeric = values.null_count() == 0 and values.is_finite().all()
            bounded = numeric and values.is_between(0.0, 1.0).all()
            binary = bounded and values.is_in([0.0, 1.0]).all()
        except pl.exceptions.PolarsError:
            bounded = binary = False
        if binary or (series.n_unique() <= 2 and re.search("truth|label|target|outcome", label)):
            hints.append(
                Suggestion(column=col, role="truth", reason="At most two labels in the preview.")
            )
        if bounded and (
            not binary or re.search(r"prob|pred|score|model|^p(?:_|$)", label) is not None
        ):
            hints.append(
                Suggestion(column=col, role="prediction", reason="Preview values lie in [0, 1].")
            )
        if (
            re.search(r"(^id$|_id$|^id_|_key$|^key$|uuid)", label)
            and series.n_unique() == frame.height
        ):
            hints.append(
                Suggestion(
                    column=col, role="id", reason="Named like a key and unique in the preview."
                )
            )
        if series.dtype.is_temporal() or (
            series.dtype == pl.String and series.str.contains(r"^\d{4}-\d{2}-\d{2}").all()
        ):
            hints.append(
                Suggestion(
                    column=col, role="time", reason="Date or timestamp values in the preview."
                )
            )
    return InspectResult(
        display_name=name,
        columns=tuple(frame.columns),
        dtypes={col: str(dtype) for col, dtype in frame.schema.items()},
        sample_rows=frame.height,
        preview=tuple(
            {c: _preview(v) for c, v in row.items()} for row in frame.iter_rows(named=True)
        ),
        suggestions=tuple(hints),
        warnings=(
            "Suggestions use at most the first 100 rows. Rare classes may be absent; "
            "confirm the mapping before the full table is validated.",
        ),
    )
