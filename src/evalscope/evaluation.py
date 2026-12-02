"""Compose a public evaluation report from aligned binary predictions."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from itertools import groupby
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import polars as pl

from .config import EvalConfig
from .models import (
    ColumnMetadata,
    ConfusionCounts,
    DatasetMetadata,
    EvaluationReport,
    Label,
    LabelMapping,
    MetricEstimate,
    ModelKind,
    ModelMetadata,
    OperatingPoint,
    PairedComparison,
    PathInput,
    QuadrantCounts,
    SamplePrivacy,
)

if TYPE_CHECKING:
    import pandas as pd

    from .server.local import StudioHandle

    DataInput = pl.DataFrame | pd.DataFrame | PathInput

_ColumnRole = Literal["truth", "prediction", "id", "group", "time", "excluded", "feature"]


def _read_frame(data: DataInput, id_col: str | None) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, (str, os.PathLike)):
        path = Path(data)
        if path.suffix.lower() == ".parquet":
            return pl.read_parquet(path)
        if path.suffix.lower() == ".csv":
            return pl.read_csv(path, schema_overrides={id_col: pl.String} if id_col else None)
        raise ValueError("data path must end with .csv or .parquet")

    try:
        import pandas as pd
    except ImportError as error:
        raise TypeError("install the pandas extra to evaluate a pandas DataFrame") from error
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a Polars or pandas DataFrame or CSV/Parquet path")
    return pl.from_pandas(data)


def _is_label(value: object) -> bool:
    return isinstance(value, (str, int, float, bool)) and (
        not isinstance(value, float) or isfinite(value)
    )


def _encode_truth(values: list[Label], requested: Label | None) -> tuple[LabelMapping, bytes]:
    if not values or not all(_is_label(value) for value in values):
        raise ValueError("truth must contain at least one row and finite non-null labels")
    classes = list(dict.fromkeys(values))
    if len(classes) > 2:
        raise ValueError("truth must be binary")

    standard = all(not isinstance(label, str) and label in (0, 1) for label in classes)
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
    return LabelMapping(positive=positive, negative=negative), bytes(
        label == positive for label in values
    )


def _model_spec(spec: str) -> tuple[str, ModelKind | None]:
    column, _, suffix = spec.rpartition(":")
    if suffix == "hard" and column:
        return column, "hard"
    if suffix == "prob" and column:
        return column, "prob"
    return spec, None


def _prediction_bits(
    values: list[object],
    *,
    model: str,
    column: str,
    override: ModelKind | None,
    threshold: float,
) -> tuple[ModelKind, bytes, list[float]]:
    scores: list[float] = []
    invalid = 0
    for value in values:
        if (
            isinstance(value, (int, float))
            and 0.0 <= value <= 1.0
            and (override != "hard" or value in (0, 1))
        ):
            scores.append(float(value))
        else:
            invalid += 1
    if invalid:
        expected = "binary decisions" if override == "hard" else "finite scores in [0, 1]"
        raise ValueError(f"model {model!r}, column {column!r}: {invalid} rows are not {expected}")

    kind: ModelKind = override or ("hard" if all(v in (0, 1) for v in scores) else "prob")
    if kind == "hard":
        return kind, bytes(int(value) for value in scores), scores
    return kind, bytes(score >= threshold for score in scores), scores


def _columns(
    frame: pl.DataFrame,
    *,
    y_true: str,
    predictions: set[str],
    id_col: str | None,
    group_col: str | None,
    time_col: str | None,
    exclude_cols: Sequence[str],
) -> tuple[ColumnMetadata, ...]:
    role_pairs: tuple[tuple[str | None, _ColumnRole], ...] = (
        (y_true, "truth"),
        (id_col, "id"),
        (group_col, "group"),
        (time_col, "time"),
    )
    roles: dict[str, _ColumnRole] = {}
    for column, role in role_pairs:
        if column is None:
            continue
        if column in roles or column in predictions:
            raise ValueError(f"column {column!r} cannot serve both {role} and another role")
        roles[column] = role
    for column in predictions:
        roles[column] = "prediction"
    for column in exclude_cols:
        roles.setdefault(column, "excluded")

    schema = frame.schema
    unknown = roles.keys() - schema.keys()
    if unknown:
        raise ValueError(f"columns are not present in data: {', '.join(sorted(unknown))}")
    return tuple(
        ColumnMetadata(name=name, dtype=str(dtype), roles=(roles.get(name, "feature"),))
        for name, dtype in schema.items()
    )


def _settings(config: EvalConfig | None, model_names: tuple[str, ...]) -> EvalConfig:
    settings = EvalConfig() if config is None else config
    active = settings.active_model or model_names[0]
    pair = settings.default_pair
    if pair is None and len(model_names) > 1:
        pair = (model_names[0], model_names[1])
    if active not in model_names:
        raise ValueError(f"active_model {active!r} is not a declared model")
    if pair is not None and not all(model in model_names for model in pair):
        raise ValueError("default_pair contains an undeclared model")
    return settings.model_copy(update={"active_model": active, "default_pair": pair})


def _roc_auc(truth: bytes, scores: list[float], positives: int, negatives: int) -> float:
    """Count concordant positive/negative pairs, giving half credit to ties."""
    ascending = sorted(zip(scores, truth, strict=True))
    negatives_below = twice_wins = 0
    for _, group in groupby(ascending, key=lambda item: item[0]):
        tied_truth = [label for _, label in group]
        tied_pos = sum(tied_truth)
        tied_neg = len(tied_truth) - tied_pos
        twice_wins += tied_pos * (2 * negatives_below + tied_neg)
        negatives_below += tied_neg
    return twice_wins / (2 * positives * negatives)


def _metrics(
    confusion: ConfusionCounts, kind: ModelKind, truth: bytes, scores: list[float]
) -> dict[str, MetricEstimate]:
    total = len(truth)
    estimates = {
        "accuracy": MetricEstimate(
            metric_id="accuracy",
            value=(confusion["TP"] + confusion["TN"]) / total,
            unit="fraction",
            direction="higher",
            support=total,
            denominator=total,
        )
    }
    reason = (
        "Probability scores are unavailable for hard-label models."
        if kind == "hard"
        else "Probability metrics are not computed by the first vertical slice."
    )
    positive = confusion["TP"] + confusion["FN"]
    negative = total - positive
    auc = None
    if kind == "prob":
        if positive and negative:
            auc = _roc_auc(truth, scores, positive, negative)
        else:
            reason = "ROC AUC requires both truth classes."
    estimates["roc_auc"] = MetricEstimate(
        metric_id="roc_auc",
        value=auc,
        unit="fraction",
        direction="higher",
        support=total,
        denominator=positive * negative,
        reason=reason if auc is None else None,
    )
    return estimates


def evaluate(
    data: DataInput,
    *,
    y_true: str,
    models: Mapping[str, str],
    id_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    exclude_cols: Sequence[str] = (),
    pos_label: Label | None = None,
    config: EvalConfig | None = None,
) -> EvaluationReport:
    """Evaluate ordered binary predictions without starting a server."""
    if not models or any(not model.strip() for model in models):
        raise ValueError("declare at least one model, with nonblank names")
    names = tuple(models)
    settings = _settings(config, names)
    specs = {name: _model_spec(spec) for name, spec in models.items()}
    frame = _read_frame(data, id_col)
    columns = _columns(
        frame,
        y_true=y_true,
        predictions={column for column, _ in specs.values()},
        id_col=id_col,
        group_col=group_col,
        time_col=time_col,
        exclude_cols=exclude_cols,
    )
    label_mapping, truth = _encode_truth(frame[y_true].to_list(), pos_label)
    if id_col is not None:
        ids = frame[id_col]
        if ids.null_count() or ids.n_unique() != len(ids):
            raise ValueError("id_col must contain non-null, unique IDs")
    if group_col is not None and frame[group_col].null_count():
        raise ValueError("group_col must contain non-null group IDs")

    total = len(truth)
    model_metadata: list[ModelMetadata] = []
    points: dict[str, OperatingPoint] = {}
    confusions: dict[str, ConfusionCounts] = {}
    leaderboard: dict[str, dict[str, MetricEstimate]] = {}
    correctness: dict[str, bytes] = {}
    for name, (column, override) in specs.items():
        kind, pred, scores = _prediction_bits(
            frame[column].to_list(),
            model=name,
            column=column,
            override=override,
            threshold=settings.threshold,
        )
        counts = [0, 0, 0, 0]
        for actual, decision in zip(truth, pred, strict=True):
            counts[2 * actual + decision] += 1
        tn, fp, fn, tp = counts
        confusion = ConfusionCounts(TP=tp, FP=fp, FN=fn, TN=tn)
        confusions[name] = confusion
        model_metadata.append(ModelMetadata(name=name, column=column, kind=kind))
        points[name] = OperatingPoint(
            model=name,
            method="threshold" if kind == "prob" else "hard_label",
            threshold=settings.threshold if kind == "prob" else None,
            decision_rule=">=" if kind == "prob" else "identity",
            costs=settings.costs,
        )
        leaderboard[name] = _metrics(confusion, kind, truth, scores)
        correctness[name] = bytes(a == b for a, b in zip(truth, pred, strict=True))

    report = EvaluationReport(
        metadata=DatasetMetadata(
            display_name="Evaluation dataset",
            row_count=total,
            feature_count=sum("feature" in column_meta.roles for column_meta in columns),
            columns=columns,
            y_true=y_true,
            pos_label=label_mapping.positive,
            label_mapping=label_mapping,
            model_names=names,
            models=tuple(model_metadata),
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
        ),
        config=settings,
        operating_points=points,
        leaderboard=leaderboard,
        confusions=confusions,
        comparisons=(_build_comparison(correctness, *settings.default_pair),)
        if settings.default_pair is not None
        else (),
        privacy=SamplePrivacy(population_total=total, sample_cap=0, redacted=True),
    )
    report._correctness = correctness
    return report


def _build_comparison(
    correctness: Mapping[str, bytes], model_a: str, model_b: str
) -> PairedComparison:
    counts = [0, 0, 0, 0]
    for a, b in zip(correctness[model_a], correctness[model_b], strict=True):
        counts[2 * a + b] += 1
    both_wrong, only_b, only_a, both_right = counts
    total = sum(counts)
    return PairedComparison(
        model_a=model_a,
        model_b=model_b,
        quadrants=QuadrantCounts(
            both_wrong=both_wrong,
            only_b_right=only_b,
            only_a_right=only_a,
            both_right=both_right,
        ),
        deltas={
            "accuracy": MetricEstimate(
                metric_id="accuracy",
                value=(only_b - only_a) / total,
                unit="fraction",
                direction="higher",
                support=total,
                denominator=total,
            )
        },
    )


def _compare(report: EvaluationReport, model_a: str, model_b: str) -> PairedComparison:
    if model_a == model_b or any(
        title not in report.metadata.model_names for title in (model_a, model_b)
    ):
        raise ValueError("comparison requires two distinct declared models")
    for captured in report.comparisons:
        if (captured.model_a, captured.model_b) == (model_a, model_b):
            return captured
    if model_a in report._correctness and model_b in report._correctness:
        return _build_comparison(report._correctness, model_a, model_b)
    return PairedComparison(
        model_a=model_a,
        model_b=model_b,
        reason="This ordered comparison was not captured; original evaluation data is required.",
    )


def _to_markdown(report: EvaluationReport) -> str:
    lines = [
        "# Evaluation report",
        "",
        f"Rows: {report.metadata.row_count}",
        "",
        "| Model | TP | FP | FN | TN |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in report.metadata.model_names:
        escaped = name.replace("\\", "\\\\").replace("|", r"\|").replace("<", "&lt;")
        escaped = " ".join(escaped.splitlines())
        counts = report.confusions[name]
        lines.append(
            f"| {escaped} | {counts['TP']} | {counts['FP']} | {counts['FN']} | {counts['TN']} |"
        )
    return "\n".join([*lines, "", report.metadata.provenance_note, ""])


def launch(
    data: DataInput | None = None,
    *,
    port: int | None = None,
    no_open: bool = False,
    **kwargs: object,
) -> StudioHandle:
    """Start the local studio; evaluation options are passed through unchanged."""
    from .vertical import launch as launch_vertical

    return launch_vertical(data, port=port, no_open=no_open, **kwargs)
