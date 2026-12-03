"""Validate binary inputs and align every prediction to the original base order."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
import polars as pl
from numpy.typing import NDArray

from .config import TaskKind
from .csvio import scan_csv_path
from .inspection import inspect_dataset as inspect_dataset
from .models import ColumnMetadata, DatasetMetadata, Label, LabelMapping, ModelKind, ModelMetadata
from .upstream import read_badge

if TYPE_CHECKING:
    import pandas as pd

    from .models import PathInput

    DataInput = pl.DataFrame | pd.DataFrame | PathInput
    ModelFile = str | tuple[DataInput, str | Sequence[str]]

_ColumnRole = Literal["truth", "prediction", "id", "group", "time", "weight", "excluded", "feature"]
_Scalar = TypeVar("_Scalar", bound=np.generic)
_Schema = Mapping[str, pl.DataType]
MULTICLASS_PROB_SUM_TOL = 1e-4


@dataclass(frozen=True, slots=True, eq=False)
class AlignedDataset:
    """In-memory source data, not part of any report or snapshot payload."""

    _frame: pl.DataFrame = field(repr=False)
    ordinals: NDArray[np.int64] = field(repr=False)
    y: NDArray[np.bool_] = field(repr=False)
    scores: Mapping[str, NDArray[np.float64]] = field(repr=False)
    groups: NDArray[np.int64] | None = field(repr=False)
    _times: pl.Series | None = field(repr=False)
    features: tuple[str, ...]
    _metadata: DatasetMetadata = field(repr=False)
    base_schema: _Schema
    model_schemas: Mapping[str, _Schema]
    y_float: NDArray[np.float64] | None = field(default=None, repr=False)
    y_int: NDArray[np.int64] | None = field(default=None, repr=False)
    probs: Mapping[str, NDArray[np.float64]] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )
    pred_int: Mapping[str, NDArray[np.int64]] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )
    weights: NDArray[np.float64] | None = field(default=None, repr=False)

    @property
    def target_values(self) -> NDArray[np.float64]:
        if self.y_float is not None:
            return self.y_float
        return self.y.astype(np.float64)

    @property
    def frame(self) -> pl.DataFrame:
        """A cheap copy-on-write view of the untouched base columns and row order."""
        return self._frame.clone()

    @property
    def times(self) -> pl.Series | None:
        return self._times.clone() if self._times is not None else None

    @property
    def metadata(self) -> DatasetMetadata:
        return self._metadata.model_copy(deep=True)


def _readonly(array: NDArray[_Scalar]) -> NDArray[_Scalar]:
    # A bytes-backed array cannot be made writable through setflags().
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _is_csv(data: DataInput) -> bool:
    return isinstance(data, (str, os.PathLike)) and Path(data).suffix.lower() == ".csv"


def _read_frame(data: DataInput, id_col: str | None, group_col: str | None = None) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data.clone()
    if isinstance(data, (str, os.PathLike)):
        path = Path(data)
        if path.suffix.lower() == ".parquet":
            return pl.read_parquet(path)
        if path.suffix.lower() == ".csv":
            keys = (column for column in (id_col, group_col) if column is not None)
            return scan_csv_path(path, string_columns=keys).collect()
        raise ValueError("data path must end with .csv or .parquet")
    try:
        import pandas as pd
    except ImportError as error:
        raise TypeError("install the pandas extra to evaluate a pandas DataFrame") from error
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a Polars or pandas DataFrame or CSV/Parquet path")
    return pl.from_pandas(data)


def _strip_kind(spec: str) -> tuple[str, ModelKind | None]:
    stem, sep, suffix = spec.rpartition(":")
    if sep and suffix in ("hard", "prob"):
        return stem, "hard" if suffix == "hard" else "prob"
    return spec, None


def _model_spec(spec: str | Sequence[str]) -> tuple[tuple[str, ...], ModelKind | None]:
    if isinstance(spec, str):
        column, kind = _strip_kind(spec)
        if not column.strip():
            raise ValueError("prediction column must not be blank")
        return (column,), kind
    if isinstance(spec, Sequence) and not isinstance(spec, (bytes, bytearray)):
        cols = tuple(spec)
        if len(cols) < 2 or any(not isinstance(c, str) or not c.strip() for c in cols):
            raise ValueError("multiclass probability model requires at least 2 column names")
        if len(set(cols)) != len(cols):
            raise ValueError("multiclass probability columns must be distinct")
        return cols, "multiclass_prob"
    raise ValueError("a model mapping must be COL, COL:prob/hard, or a sequence of class columns")


def _file_spec(spec: ModelFile) -> tuple[DataInput, tuple[str, ...], ModelKind | None]:
    if isinstance(spec, tuple) and len(spec) == 2:
        source, column_spec = spec
        if isinstance(source, str) and not source.strip():
            raise ValueError("prediction file path must not be blank")
        columns, kind = _model_spec(column_spec)
        return source, columns, kind
    if isinstance(spec, str):
        path_column, kind = _strip_kind(spec)
        path, sep, column = path_column.rpartition(":")
        if sep and path.strip() and column.strip():
            if "," in column and kind is None:
                cols = tuple(part.strip() for part in column.split(","))
                if len(cols) >= 2 and all(cols) and len(set(cols)) == len(cols):
                    return path, cols, "multiclass_prob"
            return path, (column,), kind
    raise ValueError("a model file mapping must be PATH:COL[:prob|:hard] or (source, column)")


def _is_label(value: object) -> bool:
    return isinstance(value, (str, int, float, bool)) and (
        not isinstance(value, float) or isfinite(value)
    )


def _label_key(value: Label) -> tuple[type, Label]:
    if isinstance(value, bool):
        return (bool, value)
    if isinstance(value, int):
        return (int, value)
    if isinstance(value, float):
        return (float, value)
    return (str, value)


def _validate_class_labels(class_labels: Sequence[Label] | None) -> tuple[Label, ...]:
    if class_labels is None or isinstance(class_labels, str):
        raise ValueError("multiclass evaluation requires an explicit sequence of class_labels")
    ordered = tuple(class_labels)
    if len(ordered) < 2 or not all(_is_label(label) for label in ordered):
        raise ValueError("class_labels must contain at least 2 finite non-null scalar labels")
    seen: set[tuple[type, Label]] = set()
    for label in ordered:
        key = _label_key(label)
        if key in seen:
            raise ValueError(f"duplicate class label {label!r} in class_labels")
        seen.add(key)
    return ordered


def _map_labels(
    series: pl.Series, class_labels: tuple[Label, ...], *, role: str
) -> NDArray[np.int64]:
    dtype = series.dtype
    if dtype not in (pl.String, pl.Categorical, pl.Enum, pl.Boolean) and not (
        dtype.is_integer() or dtype.is_float()
    ):
        raise ValueError(f"{role} must contain finite non-null string, numeric, or Boolean labels")
    if series.null_count():
        raise ValueError(f"{role} must not contain null labels")
    index_by_label: dict[tuple[type, Label], int] = {
        _label_key(label): idx for idx, label in enumerate(class_labels)
    }
    raw_values = series.to_list()
    out = np.empty(len(raw_values), dtype=np.int64)
    for row_idx, val in enumerate(raw_values):
        if not _is_label(val):
            raise ValueError(f"{role} contains non-finite label {val!r}")
        key = _label_key(val)
        mapped = index_by_label.get(key)
        if mapped is None:
            raise ValueError(
                f"{role} label {val!r} ({type(val).__name__}) is not in declared class_labels"
            )
        out[row_idx] = mapped
    return _readonly(out)


def _multiclass_prob_prediction(
    series_list: Sequence[pl.Series],
    *,
    model: str,
    columns: tuple[str, ...],
    class_labels: tuple[Label, ...],
    csv_input: bool,
) -> tuple[ModelKind, NDArray[np.float64], NDArray[np.int64]]:
    if len(columns) != len(class_labels):
        raise ValueError(
            f"model {model!r} provides {len(columns)} score columns, expected {len(class_labels)} "
            f"matching class_labels"
        )
    cols = []
    for series, col_name in zip(series_list, columns, strict=True):
        arr = _finite_numeric(
            series, role=f"model {model!r} score {col_name!r}", csv_input=csv_input
        )
        if np.any((arr < 0.0) | (arr > 1.0)):
            bad = int(np.count_nonzero((arr < 0.0) | (arr > 1.0)))
            raise ValueError(f"model {model!r}, column {col_name!r}: {bad} scores outside [0, 1]")
        cols.append(arr)
    prob_matrix = np.column_stack(cols)
    row_sums = np.sum(prob_matrix, axis=1)
    deviations = np.abs(row_sums - 1.0)
    bad_rows = deviations > MULTICLASS_PROB_SUM_TOL
    if np.any(bad_rows):
        count = int(np.count_nonzero(bad_rows))
        max_dev = float(np.max(deviations))
        raise ValueError(
            f"model {model!r}: {count} rows have class probabilities summing outside "
            f"1.0 +/- {MULTICLASS_PROB_SUM_TOL:.0e} (max deviation {max_dev:.6g})"
        )
    # Deterministic argmax: np.argmax picks lowest declared class index on ties.
    pred = np.asarray(np.argmax(prob_matrix, axis=1), dtype=np.int64)
    return "multiclass_prob", _readonly(prob_matrix), _readonly(pred)


def _multiclass_hard_prediction(
    series: pl.Series,
    *,
    model: str,
    column: str,
    class_labels: tuple[Label, ...],
) -> tuple[ModelKind, NDArray[np.int64]]:
    pred = _map_labels(series, class_labels, role=f"model {model!r} column {column!r}")
    return "multiclass_hard", pred


def _encode_truth(
    series: pl.Series, requested: Label | None
) -> tuple[LabelMapping, NDArray[np.bool_]]:
    dtype = series.dtype
    if dtype not in (pl.String, pl.Categorical, pl.Enum, pl.Boolean) and not (
        dtype.is_integer() or dtype.is_float()
    ):
        raise ValueError("truth must contain finite non-null string, numeric, or Boolean labels")
    if series.null_count():
        raise ValueError("truth must not contain null labels")
    classes: list[Label] = series.unique().to_list()
    if len(classes) > 2 or not classes or not all(_is_label(label) for label in classes):
        raise ValueError("truth must be binary with finite non-null labels")
    standard = all(not isinstance(label, str) and label in (0, 1) for label in classes)
    if not standard and len(classes) != 2:
        raise ValueError("single-class truth is supported only for 0/1 or Boolean labels")
    if requested is not None:
        if not _is_label(requested):
            raise ValueError("pos_label must be a finite scalar")
        matches = [
            label for label in classes if label == requested and type(label) is type(requested)
        ]
        if not matches:
            raise ValueError("pos_label must match an observed truth label and its type")
        positive = matches[0]
        negative = next((label for label in classes if label != positive), None)
        if standard and negative is None:
            negative = type(positive)(1 - int(positive))
    elif standard:
        positive = type(classes[0])(1)
        negative = type(classes[0])(0)
    else:
        raise ValueError("pos_label is required for binary truth outside 0/1 and bool")
    encoded = np.asarray((series == positive).to_numpy(), dtype=np.bool_)
    return LabelMapping(positive=positive, negative=negative), _readonly(encoded)


def _finite_numeric(series: pl.Series, *, role: str, csv_input: bool) -> NDArray[np.float64]:
    values = series
    if csv_input and series.dtype == pl.String:
        values = series.cast(pl.Float64, strict=False)
    if values.dtype == pl.Boolean or not values.dtype.is_numeric():
        raise ValueError(f"{role} column {series.name!r} must be finite numeric values")
    arr = np.asarray(values.cast(pl.Float64).to_numpy(), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(f"{role} column {series.name!r} has {bad} null or non-finite values")
    return _readonly(arr)


def _validate_weights(series: pl.Series, *, csv_input: bool) -> NDArray[np.float64]:
    arr = _finite_numeric(series, role="weight", csv_input=csv_input)
    if np.any(arr < 0):
        bad = int(np.count_nonzero(arr < 0))
        raise ValueError(f"weight_col {series.name!r} has {bad} negative values")
    if float(np.sum(arr)) <= 0.0:
        raise ValueError(f"weight_col {series.name!r} must have a strictly positive total weight")
    return arr


def _regression_prediction(
    series: pl.Series,
    *,
    model: str,
    column: str,
    override: ModelKind | None,
    csv_input: bool,
) -> tuple[ModelKind, NDArray[np.float64]]:
    if override in ("hard", "prob"):
        raise ValueError(
            f"model {model!r}: :{override} suffix is only valid for binary classification"
        )
    arr = _finite_numeric(series, role=f"model {model!r} prediction", csv_input=csv_input)
    return "continuous", arr


def _prediction(
    series: pl.Series,
    *,
    model: str,
    column: str,
    override: ModelKind | None,
    csv_input: bool,
) -> tuple[ModelKind, NDArray[np.float64]]:
    if override == "continuous":
        raise ValueError(f"model {model!r}: :continuous is only valid for regression")
    values = series
    if series.dtype == pl.Boolean:
        values = series.cast(pl.UInt8)
    elif csv_input and series.dtype == pl.String:
        # One malformed CSV token can change the inferred dtype of the whole column.
        # Validate raw tokens individually without changing the untouched source frame.
        values = series.cast(pl.Float64, strict=False)
    hard = False
    if not values.dtype.is_numeric():
        invalid = len(values)
    else:
        binary = ((values == 0) | (values == 1)).fill_null(False)
        hard = bool(binary.all())
        valid = binary if override == "hard" else values.is_between(0, 1).fill_null(False)
        invalid = len(values) - int(valid.sum() or 0)
    if invalid:
        expected = "binary decisions" if override == "hard" else "finite numeric scores in [0, 1]"
        raise ValueError(
            f"model {model!r}, column {column!r}: {invalid} invalid rows; expected {expected}"
        )
    kind: ModelKind = override or ("hard" if hard else "prob")
    scores = np.asarray(values.cast(pl.Float64).to_numpy(), dtype=np.float64)
    return kind, _readonly(scores)


def _columns(
    frame: pl.DataFrame,
    *,
    role_columns: Mapping[_ColumnRole, str | None],
    predictions: set[str],
    exclude_cols: Sequence[str],
) -> tuple[ColumnMetadata, ...]:
    roles: dict[str, _ColumnRole] = {}
    for role, column in role_columns.items():
        if column is None:
            continue
        if not isinstance(column, str) or not column.strip():
            raise ValueError(f"mapped {role} column must be a nonblank string")
        if column in roles or column in predictions:
            raise ValueError(f"column {column!r} cannot serve both {role} and another role")
        roles[column] = role
    for column in predictions:
        roles[column] = "prediction"
    if isinstance(exclude_cols, str) or any(
        not isinstance(column, str) or not column.strip() for column in exclude_cols
    ):
        raise ValueError("exclude_cols must be a sequence of nonblank column names")
    for column in exclude_cols:
        roles.setdefault(column, "excluded")
    schema = frame.schema
    unknown = roles.keys() - schema.keys()
    if unknown:
        raise ValueError(f"columns are not present in base data: {', '.join(sorted(unknown))}")
    return tuple(
        ColumnMetadata(name=name, dtype=str(dtype), roles=(roles.get(name, "feature"),))
        for name, dtype in schema.items()
    )


def _missing_key_mask(series: pl.Series) -> pl.Series:
    mask = series.is_null()
    if series.dtype.is_float():
        mask = mask | series.is_nan().fill_null(False)
    return mask


def _validate_unique_keys(series: pl.Series, source: str) -> None:
    mask = _missing_key_mask(series)
    missing = int(mask.sum() or 0)
    present = series.filter(~mask) if missing else series
    try:
        duplicates = len(present) - present.n_unique()
    except pl.exceptions.PolarsError as error:
        raise ValueError(
            f"{source} ID column {series.name!r} has unsupported type {series.dtype}"
        ) from error
    if missing or duplicates:
        raise ValueError(
            f"{source} ID column {series.name!r} must contain non-null, unique IDs: "
            f"{missing} null/NaN IDs, {duplicates} duplicate IDs"
        )


def _join_keys(left: pl.Series, right: pl.Series, model: str) -> tuple[pl.Series, pl.Series]:
    key = "_key"
    a, b = left.dtype, right.dtype
    # Logical strings are equivalent regardless of dictionary encoding.
    if a in (pl.String, pl.Categorical, pl.Enum) and b in (pl.String, pl.Categorical, pl.Enum):
        return left.cast(pl.String).alias(key), right.cast(pl.String).alias(key)
    if a == b or b == pl.Null:
        return left.alias(key), right.cast(a).alias(key)
    if a.is_integer() and b.is_integer():
        try:
            return left.cast(pl.Int128).alias(key), right.cast(pl.Int128).alias(key)
        except pl.exceptions.PolarsError:
            pass
    if a.is_float() and b.is_float():
        return left.cast(pl.Float64).alias(key), right.cast(pl.Float64).alias(key)
    raise ValueError(
        f"model {model!r} ID column {left.name!r} has incompatible types: "
        f"base {a}, predictions {b}; use matching ID types without coercing distinct keys"
    )


def _align(
    base_keys: pl.Series, source: pl.DataFrame, *, id_col: str, column: str, model: str
) -> pl.Series:
    return _align_many(base_keys, source, id_col=id_col, columns=(column,), model=model)[0]


def _align_many(
    base_keys: pl.Series,
    source: pl.DataFrame,
    *,
    id_col: str,
    columns: tuple[str, ...],
    model: str,
) -> list[pl.Series]:
    if id_col in columns:
        raise ValueError(f"model {model!r} prediction column cannot also be ID column {id_col!r}")
    absent = [name for name in (id_col, *columns) if name not in source]
    if absent:
        raise ValueError(f"model {model!r} is missing columns: {', '.join(absent)}")
    source_keys = source[id_col]
    _validate_unique_keys(source_keys, f"model {model!r}")
    left_key, right_key = _join_keys(base_keys, source_keys, model)
    left = left_key.to_frame()
    aliases = [f"_prediction_{idx}" for idx in range(len(columns))]
    right = right_key.to_frame().with_columns(
        *(source[col].alias(alias) for col, alias in zip(columns, aliases, strict=True))
    )
    try:
        missing = left.join(right, on="_key", how="anti").height
        extra = right.join(left, on="_key", how="anti").height
        if missing or extra:
            raise ValueError(
                f"model {model!r} ID mismatch: {missing} missing IDs, {extra} extra IDs"
            )
        joined = left.join(right, on="_key", how="left", validate="1:1", maintain_order="left")
    except pl.exceptions.PolarsError as error:
        raise ValueError(
            f"model {model!r} ID column {id_col!r} cannot be aligned losslessly"
        ) from error
    return [joined[alias].alias(col) for col, alias in zip(columns, aliases, strict=True)]


def _group_codes(series: pl.Series) -> NDArray[np.int64]:
    missing = int(_missing_key_mask(series).sum() or 0)
    if missing:
        raise ValueError(
            f"group_col {series.name!r} has {missing} missing group IDs; "
            "choose or supply a complete group column"
        )
    # Factorize natively: Python conversion can truncate nanosecond datetime keys.
    keys = series.alias("_key").to_frame()
    try:
        lookup = keys.unique(maintain_order=True).with_row_index("_code")
        codes = keys.join(lookup, on="_key", how="left", validate="m:1", maintain_order="left")[
            "_code"
        ]
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"group_col {series.name!r} must contain compatible group IDs") from error
    return _readonly(np.asarray(codes.to_numpy(), dtype=np.int64))


def _parse_iso_utc(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.strip())
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def _utc_times(series: pl.Series) -> pl.Series:
    dtype = series.dtype
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return series.dt.replace_time_zone("UTC")
        return series.dt.convert_time_zone("UTC")
    utc = pl.Datetime(time_unit="us", time_zone="UTC")
    if dtype == pl.Date:
        return series.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    if dtype in (pl.String, pl.Categorical, pl.Enum):
        return series.cast(pl.String).map_elements(_parse_iso_utc, return_dtype=utc)
    return pl.Series(series.name, [None] * len(series), dtype=utc)


def load_dataset(
    data: DataInput | None = None,
    *,
    y_true: str,
    models: Mapping[str, str | Sequence[str]] | None = None,
    base: DataInput | None = None,
    model_files: Mapping[str, ModelFile] | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    weight_col: str | None = None,
    exclude_cols: Sequence[str] = (),
    pos_label: Label | None = None,
    class_labels: Sequence[Label] | None = None,
    task: TaskKind = "binary",
    splitlint_report: PathInput | None = None,
    display_name: str | None = None,
) -> AlignedDataset:
    """Load one table or losslessly key-align separately supplied prediction tables."""
    if task not in ("binary", "regression", "multiclass"):
        raise ValueError(f"unsupported task {task!r}")
    if task != "binary" and pos_label is not None:
        raise ValueError("pos_label is only valid for binary classification")
    if task != "multiclass" and class_labels is not None:
        raise ValueError("class_labels is only valid for multiclass classification")
    if data is not None:
        if base is not None or model_files is not None or models is None:
            raise ValueError(
                "single-table input requires data and models, without base/model_files"
            )
        source = data
    elif base is not None and model_files is not None and models is None:
        if id_col is None:
            raise ValueError("joined input requires an explicit id_col")
        source = base
    else:
        raise ValueError("provide exactly one input mode: data and models, or base and model_files")

    if display_name is None:
        display_name = (
            Path(source).name if isinstance(source, (str, os.PathLike)) else "Evaluation dataset"
        )
    elif not display_name.strip():
        raise ValueError("display_name must not be blank")

    single = {} if models is None else dict(models.items())
    separate = {} if model_files is None else dict(model_files.items())
    declared = models if models is not None else model_files
    assert declared is not None
    names = tuple(declared)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("declare at least one model, with nonblank names")
    if len(set(names)) != len(names):
        raise ValueError("duplicate model names are not allowed")
    specs = {name: _model_spec(single[name]) for name in names} if models is not None else {}
    files = {name: _file_spec(separate[name]) for name in names} if model_files is not None else {}

    frame = _read_frame(source, id_col, group_col)
    if frame.height == 0:
        raise ValueError("base data must have at least one row")
    columns = _columns(
        frame,
        role_columns={
            "truth": y_true,
            "id": id_col,
            "group": group_col,
            "time": time_col,
            "weight": weight_col,
        },
        predictions={col for cols, _ in specs.values() for col in cols},
        exclude_cols=exclude_cols,
    )
    base_is_csv = _is_csv(source)
    weights = (
        _validate_weights(frame[weight_col], csv_input=base_is_csv)
        if weight_col is not None
        else None
    )
    ordered_classes: tuple[Label, ...] = ()
    y_float: NDArray[np.float64] | None = None
    y_int: NDArray[np.int64] | None = None
    if task == "regression":
        mapping = None
        y_float = _finite_numeric(frame[y_true], role="truth", csv_input=base_is_csv)
        y = _readonly(np.zeros(frame.height, dtype=np.bool_))
    elif task == "multiclass":
        mapping = None
        ordered_classes = _validate_class_labels(class_labels)
        y_int = _map_labels(frame[y_true], ordered_classes, role="truth")
        y = _readonly(np.zeros(frame.height, dtype=np.bool_))
    else:
        mapping, y = _encode_truth(frame[y_true], pos_label)
    keys = frame[id_col] if id_col is not None else None
    if keys is not None:
        _validate_unique_keys(keys, "base")
    groups = _group_codes(frame[group_col]) if group_col is not None else None
    times = _utc_times(frame[time_col]) if time_col is not None else None
    invalid_times = times.null_count() if times is not None else 0
    features = tuple(item.name for item in columns if item.roles == ("feature",))

    model_metadata: list[ModelMetadata] = []
    scores: dict[str, NDArray[np.float64]] = {}
    probs: dict[str, NDArray[np.float64]] = {}
    pred_int: dict[str, NDArray[np.int64]] = {}
    schemas: dict[str, _Schema] = {}
    base_schema: _Schema = MappingProxyType(dict(frame.schema))
    for name in names:
        if name in files:
            model_input, model_cols, override = files[name]
            assert id_col is not None and keys is not None
            model_frame = _read_frame(model_input, id_col)
            series_list = _align_many(
                keys, model_frame, id_col=id_col, columns=model_cols, model=name
            )
            schemas[name] = MappingProxyType(dict(model_frame.schema))
        else:
            model_cols, override = specs[name]
            model_input = source
            series_list = [frame[col] for col in model_cols]
            schemas[name] = base_schema
        if task != "multiclass" and len(model_cols) > 1:
            raise ValueError(
                f"model {name!r}: multi-column score sequences are only valid for task='multiclass'"
            )
        if task == "regression":
            kind, scores[name] = _regression_prediction(
                series_list[0],
                model=name,
                column=model_cols[0],
                override=override,
                csv_input=_is_csv(model_input),
            )
            model_metadata.append(ModelMetadata(name=name, column=model_cols[0], kind=kind))
        elif task == "multiclass":
            if len(model_cols) > 1 or override == "multiclass_prob":
                if override == "hard":
                    raise ValueError(
                        f"model {name!r}: :hard suffix is invalid with multi-column scores"
                    )
                kind, probs[name], pred_int[name] = _multiclass_prob_prediction(
                    series_list,
                    model=name,
                    columns=model_cols,
                    class_labels=ordered_classes,
                    csv_input=_is_csv(model_input),
                )
                model_metadata.append(
                    ModelMetadata(name=name, column=model_cols[0], kind=kind, columns=model_cols)
                )
            else:
                if override == "prob":
                    raise ValueError(
                        f"model {name!r}: multiclass probability models require one score column "
                        "per class in class_labels order"
                    )
                kind, pred_int[name] = _multiclass_hard_prediction(
                    series_list[0],
                    model=name,
                    column=model_cols[0],
                    class_labels=ordered_classes,
                )
                model_metadata.append(
                    ModelMetadata(name=name, column=model_cols[0], kind=kind, columns=model_cols)
                )
        else:
            kind, scores[name] = _prediction(
                series_list[0],
                model=name,
                column=model_cols[0],
                override=override,
                csv_input=_is_csv(model_input),
            )
            model_metadata.append(ModelMetadata(name=name, column=model_cols[0], kind=kind))

    metadata = DatasetMetadata(
        display_name=display_name,
        row_count=frame.height,
        feature_count=len(features),
        columns=columns,
        y_true=y_true,
        task=task,
        pos_label=mapping.positive if mapping is not None else None,
        label_mapping=mapping,
        class_labels=ordered_classes,
        model_names=names,
        models=tuple(model_metadata),
        id_col=id_col,
        group_col=group_col,
        time_col=time_col,
        weight_col=weight_col,
        effective_features=features,
        invalid_times=invalid_times,
        upstream=read_badge(splitlint_report) if splitlint_report is not None else None,
        warnings=(
            f"{invalid_times} rows have invalid or missing times and are omitted from trends.",
        )
        if invalid_times
        else (),
    )
    return AlignedDataset(
        _frame=frame,
        ordinals=_readonly(np.arange(frame.height, dtype=np.int64)),
        y=y,
        scores=MappingProxyType(scores),
        groups=groups,
        _times=times,
        features=features,
        _metadata=metadata,
        base_schema=base_schema,
        model_schemas=MappingProxyType(schemas),
        y_float=y_float,
        y_int=y_int,
        probs=MappingProxyType(probs),
        pred_int=MappingProxyType(pred_int),
        weights=weights,
    )
