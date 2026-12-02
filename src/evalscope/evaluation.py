"""Compose a public evaluation report from aligned binary predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .config import EvalConfig
from .loader import AlignedDataset, load_dataset
from .models import (
    ConfusionCounts,
    EvaluationReport,
    Label,
    MetricEstimate,
    ModelKind,
    OperatingPoint,
    PairedComparison,
    PathInput,
    QuadrantCounts,
    SamplePrivacy,
)

if TYPE_CHECKING:
    from .loader import DataInput, ModelFile
    from .server.local import StudioHandle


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


def _roc_auc(truth: bytes, scores: NDArray[np.float64], positives: int, negatives: int) -> float:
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
    confusion: ConfusionCounts, kind: ModelKind, truth: bytes, scores: NDArray[np.float64]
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
    data: DataInput | None = None,
    *,
    y_true: str,
    models: Mapping[str, str] | None = None,
    base: DataInput | None = None,
    model_files: Mapping[str, ModelFile] | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    exclude_cols: Sequence[str] = (),
    pos_label: Label | None = None,
    splitlint_report: PathInput | None = None,
    config: EvalConfig | None = None,
) -> EvaluationReport:
    """Evaluate ordered binary predictions without starting a server."""
    return analyze_dataset(
        load_dataset(
            data,
            y_true=y_true,
            models=models,
            base=base,
            model_files=model_files,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            exclude_cols=exclude_cols,
            pos_label=pos_label,
            splitlint_report=splitlint_report,
        ),
        config=config,
    )


def analyze_dataset(
    dataset: AlignedDataset, *, config: EvalConfig | None = None
) -> EvaluationReport:
    """Compute a report from already validated, aligned observations."""
    metadata = dataset.metadata
    settings = _settings(config, metadata.model_names)
    y = dataset.y
    truth = y.tobytes()
    total = len(y)
    points: dict[str, OperatingPoint] = {}
    confusions: dict[str, ConfusionCounts] = {}
    leaderboard: dict[str, dict[str, MetricEstimate]] = {}
    correctness: dict[str, bytes] = {}
    for model in metadata.models:
        name, kind = model.name, model.kind
        scores = dataset.scores[name]
        pred = (scores >= settings.threshold) if kind == "prob" else (scores == 1)
        confusion = ConfusionCounts(
            TP=int(np.count_nonzero(y & pred)),
            FP=int(np.count_nonzero(~y & pred)),
            FN=int(np.count_nonzero(y & ~pred)),
            TN=int(np.count_nonzero(~y & ~pred)),
        )
        confusions[name] = confusion
        points[name] = OperatingPoint(
            model=name,
            method="threshold" if kind == "prob" else "hard_label",
            threshold=settings.threshold if kind == "prob" else None,
            decision_rule=">=" if kind == "prob" else "identity",
            costs=settings.costs,
        )
        leaderboard[name] = _metrics(confusion, kind, truth, scores)
        correctness[name] = (y == pred).tobytes()

    report = EvaluationReport(
        metadata=metadata,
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
