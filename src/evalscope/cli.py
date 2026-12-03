"""Command-line entry point for the local studio and headless exports."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Annotated, Any, NoReturn

import polars as pl
import typer

from .config import EvalConfig, TaskKind
from .csvio import scan_csv_path
from .evaluation import evaluate, launch
from .export.snapshot import write_atomic
from .loader import _file_spec
from .models import EvaluationReport, Label
from .server.example import preset_inputs
from .server.local import StudioHandle

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
_CLI_ERRORS = (ValueError, TypeError, OSError, pl.exceptions.PolarsError, RuntimeError)

Table = Annotated[Path | None, typer.Argument(help="CSV or Parquet table with truth and models.")]
Base = Annotated[Path | None, typer.Option(help="Base CSV/Parquet for a keyed join.")]
Truth = Annotated[str | None, typer.Option("--y-true", help="Ground-truth column.")]
Model = Annotated[
    list[str] | None,
    typer.Option("--model", help="NAME=COL[:prob|:hard] or NAME=C1,C2,.... Repeat."),
]
ModelFile = Annotated[
    list[str] | None,
    typer.Option("--model-file", help="NAME=PATH:COL[:prob|:hard] or NAME=PATH:C1,C2,.... Repeat."),
]
Id = Annotated[str | None, typer.Option(help="Unique ID column (required for joined inputs).")]
Group = Annotated[str | None, typer.Option(help="Cluster ID column for grouped inference.")]
Time = Annotated[str | None, typer.Option(help="Date or timestamp column for trends.")]
Weight = Annotated[
    str | None, typer.Option("--weight-col", help="Nonnegative sample weight column.")
]
TaskOpt = Annotated[
    TaskKind, typer.Option("--task", help="Evaluation task: binary, regression, or multiclass.")
]
Exclude = Annotated[
    list[str] | None, typer.Option("--exclude-col", help="Exclude a feature column. Repeat.")
]
PosLabel = Annotated[str | None, typer.Option(help="Positive class label, using its column type.")]
ClassLabel = Annotated[
    list[str] | None,
    typer.Option("--class-label", help="Ordered multiclass label (repeat or comma-separated)."),
]
Badge = Annotated[Path | None, typer.Option(help="Optional companion splitlint report JSON.")]
Cap = Annotated[int | None, typer.Option(min=0, help="Maximum embedded sample rows (default 200).")]
Redact = Annotated[bool, typer.Option("--no-samples", help="Omit row samples and score scatter.")]
Port = Annotated[
    int | None, typer.Option(min=0, max=65535, help="Explicit loopback port (0: auto).")
]
NoOpen = Annotated[bool, typer.Option("--no-open", help="Do not open a browser.")]


@app.callback()
def main() -> None:
    """Analyze held-out binary predictions or start the local studio."""


def _fail(error: Exception) -> NoReturn:
    typer.echo(f"Error: {error}", err=True)
    raise typer.Exit(2) from error


def _mappings(entries: list[str] | None, flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in entries or ():
        name, equal, value = item.partition("=")
        if not equal or not name.strip() or not value.strip():
            raise ValueError(f"{flag} requires NAME=VALUE.")
        if name in out:
            raise ValueError(f"Duplicate model name {name!r} in {flag}.")
        out[name] = value
    return out


@dataclass(frozen=True)
class _Inputs:
    path: Path | None
    truth: str | None
    pos_label: str | None
    class_labels: tuple[str, ...]
    paths: tuple[Path, ...]
    options: Mapping[str, Any]

    def evaluation_options(self) -> dict[str, Any]:
        options = dict(self.options)
        if self.pos_label is not None:
            assert self.path is not None and self.truth is not None
            options["pos_label"] = _label(self.path, self.truth, self.pos_label)
        if self.class_labels:
            assert self.path is not None and self.truth is not None
            options["class_labels"] = tuple(
                _label(self.path, self.truth, item) for item in self.class_labels
            )
        return options


def _inputs(
    data: Path | None,
    *,
    base: Path | None,
    y_true: str | None,
    model: list[str] | None,
    model_file: list[str] | None,
    id_col: str | None,
    group_col: str | None,
    time_col: str | None,
    weight_col: str | None,
    exclude_col: list[str] | None,
    pos_label: str | None,
    class_label: list[str] | None,
    task: TaskKind,
    splitlint_report: Path | None,
    setup_allowed: bool,
) -> _Inputs:
    if base is None and data is None:
        if not setup_allowed or any(
            x is not None
            for x in (
                y_true,
                model,
                model_file,
                id_col,
                group_col,
                time_col,
                weight_col,
                exclude_col,
                pos_label,
                class_label,
                splitlint_report,
            )
        ):
            raise ValueError("Supply a table and --model, or --base and --model-file.")
        return _Inputs(None, None, None, (), (), {})
    if not y_true or not y_true.strip():
        raise ValueError("--y-true is required for mapped input.")

    raw_models = _mappings(model, "--model")
    models: dict[str, str | tuple[str, ...]] = {}
    for name, value in raw_models.items():
        if task == "multiclass" and "," in value and not value.endswith(":hard"):
            models[name] = tuple(part.strip() for part in value.split(","))
        else:
            models[name] = value
    files = _mappings(model_file, "--model-file")
    parsed_class_labels: list[str] = []
    for item in class_label or ():
        if "," in item:
            parsed_class_labels.extend(part.strip() for part in item.split(",") if part.strip())
        elif item.strip():
            parsed_class_labels.append(item.strip())
    paths: list[Path] = []
    options: dict[str, Any] = {
        "y_true": y_true,
        "id_col": id_col,
        "group_col": group_col,
        "time_col": time_col,
        "weight_col": weight_col,
        "task": task,
        "exclude_cols": tuple(exclude_col or ()),
        "splitlint_report": splitlint_report,
    }
    if base is not None:
        if data is not None or models or not files or not id_col:
            raise ValueError("Joined input requires --base, --model-file and --id-col only.")
        paths.append(base)
        for specification in files.values():
            path, _, _ = _file_spec(specification)
            assert isinstance(path, str)
            paths.append(Path(path))
        options.update(base=base, model_files=files)
    else:
        if not models or files:
            raise ValueError("Single-table input requires --model, not --model-file.")
        assert data is not None
        paths.append(data)
        options["models"] = models
    if splitlint_report is not None:
        paths.append(splitlint_report)
    return _Inputs(
        base or data, y_true, pos_label, tuple(parsed_class_labels), tuple(paths), options
    )


def _label(path: Path, column: str, raw: str) -> Label:
    columns: Mapping[str, pl.DataType]
    if path.suffix.lower() == ".csv":
        columns = scan_csv_path(path).collect_schema()
    elif path.suffix.lower() == ".parquet":
        columns = pl.read_parquet_schema(path)
    else:
        raise ValueError("data path must end with .csv or .parquet")
    if column not in columns:
        raise ValueError(f"Truth column {column!r} does not exist.")
    dtype = columns[column]
    if dtype in (pl.String, pl.Categorical, pl.Enum):
        return raw
    if dtype == pl.Boolean:
        normalized = raw.casefold()
        if normalized in ("true", "false", "0", "1"):
            return normalized in ("true", "1")
    elif dtype.is_integer() or dtype.is_float():
        try:
            value = pl.Series([raw]).cast(dtype).item()
            if isinstance(value, (int, float)):
                return value
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"--pos-label {raw!r} is not a valid {dtype} value.") from error
    raise ValueError(f"--pos-label {raw!r} is not a valid {dtype} value.")


def _settings(cap: int | None, no_samples: bool, defaults: EvalConfig | None = None) -> EvalConfig:
    cfg = defaults if defaults is not None else EvalConfig()
    overrides: dict[str, Any] = {}
    if cap is not None:
        overrides["max_sample_rows"] = cap
    if no_samples:
        overrides["no_samples"] = True
    return EvalConfig.model_validate(cfg.model_dump() | overrides)


def _check_outputs(inputs: Iterable[Path], destinations: Iterable[Path]) -> None:
    filenames: dict[Path, str] = {}
    inodes: dict[tuple[int, int], str] = {}
    for path, kind in (
        *((path, "input") for path in inputs),
        *((path, "output") for path in destinations),
    ):
        resolved = path.resolve()
        if kind == "output" and not path.parent.is_dir():
            raise ValueError(f"Output directory does not exist: {path.parent}")
        try:
            stat = path.stat()
        except FileNotFoundError:
            inode = None
        else:
            inode = stat.st_dev, stat.st_ino
            if kind == "output" and not S_ISREG(stat.st_mode):
                raise ValueError(f"Output must be a regular file: {path}")
        previous = filenames.get(resolved) or (inodes.get(inode) if inode is not None else None)
        if kind == "output" and previous is not None:
            if previous == "input":
                raise ValueError(f"Output overlaps an input: {path}")
            raise ValueError(f"Duplicate output destination: {path}")
        filenames[resolved] = kind
        if inode is not None:
            inodes[inode] = kind


def _serve(handle: StudioHandle) -> None:
    try:
        typer.echo(f"EvalScope Studio: {handle.url}")
        handle.wait()
    finally:
        handle.close()


@app.command("open")
def open_studio(
    data: Table = None,
    *,
    base: Base = None,
    y_true: Truth = None,
    model: Model = None,
    model_file: ModelFile = None,
    id_col: Id = None,
    group_col: Group = None,
    time_col: Time = None,
    weight_col: Weight = None,
    exclude_col: Exclude = None,
    pos_label: PosLabel = None,
    class_label: ClassLabel = None,
    task: TaskOpt = "binary",
    splitlint_report: Badge = None,
    max_sample_rows: Cap = None,
    no_samples: Redact = False,
    port: Port = None,
    no_open: NoOpen = False,
) -> None:
    """Open the studio with a mapped dataset, or start at Setup."""
    try:
        source = _inputs(
            data,
            base=base,
            y_true=y_true,
            model=model,
            model_file=model_file,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            weight_col=weight_col,
            exclude_col=exclude_col,
            pos_label=pos_label,
            class_label=class_label,
            task=task,
            splitlint_report=splitlint_report,
            setup_allowed=True,
        )
        cfg = _settings(max_sample_rows, no_samples, EvalConfig(task=task))
        _serve(launch(data, config=cfg, port=port, no_open=no_open, **source.evaluation_options()))
    except _CLI_ERRORS as error:
        _fail(error)


@app.command()
def demo(
    *,
    preset: Annotated[str, typer.Option(help="Synthetic demo preset name.")] = "credit-showdown",
    port: Port = None,
    no_open: NoOpen = False,
    max_sample_rows: Cap = None,
    no_samples: Redact = False,
) -> None:
    """Launch the studio with a generated example."""
    try:
        data, options = preset_inputs(preset)
        options = dict(options)
        preset_config = options.pop("config", None)
        defaults = EvalConfig.model_validate(preset_config) if preset_config is not None else None
        options.setdefault("display_name", preset)
        cfg = _settings(max_sample_rows, no_samples, defaults)
        _serve(launch(data, port=port, no_open=no_open, config=cfg, **options))
    except _CLI_ERRORS as error:
        _fail(error)


@app.command()
def report(
    data: Table = None,
    *,
    base: Base = None,
    y_true: Truth = None,
    model: Model = None,
    model_file: ModelFile = None,
    id_col: Id = None,
    group_col: Group = None,
    time_col: Time = None,
    weight_col: Weight = None,
    exclude_col: Exclude = None,
    pos_label: PosLabel = None,
    class_label: ClassLabel = None,
    task: TaskOpt = "binary",
    splitlint_report: Badge = None,
    max_sample_rows: Cap = None,
    no_samples: Redact = False,
    html: Annotated[Path | None, typer.Option(help="Write an offline HTML snapshot.")] = None,
    json_path: Annotated[
        Path | None, typer.Option("--json", help="Write public report JSON.")
    ] = None,
    markdown: Annotated[Path | None, typer.Option(help="Write the Markdown summary.")] = None,
) -> None:
    """Evaluate and export without starting a server; print Markdown by default."""
    try:
        source = _inputs(
            data,
            base=base,
            y_true=y_true,
            model=model,
            model_file=model_file,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            weight_col=weight_col,
            exclude_col=exclude_col,
            pos_label=pos_label,
            class_label=class_label,
            task=task,
            splitlint_report=splitlint_report,
            setup_allowed=False,
        )
        outputs = tuple(path for path in (html, json_path, markdown) if path is not None)
        _check_outputs(source.paths, outputs)
        cfg = _settings(max_sample_rows, no_samples, EvalConfig(task=task))
        result = evaluate(data, config=cfg, **source.evaluation_options())
        if html is not None:
            result.to_html(html)
        if json_path is not None:
            result.to_json(json_path)
        if markdown is not None:
            write_atomic(markdown, result.to_markdown())
        if not outputs:
            typer.echo(result.to_markdown(), nl=False)
    except _CLI_ERRORS as error:
        _fail(error)


@app.command()
def schema() -> None:
    """Write the public evaluation report JSON Schema to stdout."""
    typer.echo(json.dumps(EvaluationReport.model_json_schema(), indent=2, allow_nan=False))
