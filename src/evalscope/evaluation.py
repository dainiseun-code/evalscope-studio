"""Compose a public evaluation report from aligned binary predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .chartdata import Calibration, Curves, SweepPoint, Trends
from .config import EvalConfig
from .loader import AlignedDataset, load_dataset
from .metrics.calibration import calibration
from .metrics.classification import classify
from .metrics.thresholds import PreparedScores, decision_mask, default_point, prepare_scores, sweep
from .metrics.trends import trends
from .models import (
    ConfusionCounts,
    EvaluationReport,
    Label,
    MetricEstimate,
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


@dataclass(frozen=True)
class AnalysisContext:
    """Full-population state, kept out of every public representation."""

    dataset: AlignedDataset
    config: EvalConfig
    points: dict[str, OperatingPoint]
    masks: dict[str, NDArray[np.bool_]]
    prepared: dict[str, PreparedScores]


def prepare_context(
    dataset: AlignedDataset,
    config: EvalConfig | None = None,
    operating_points: Mapping[str, OperatingPoint] | None = None,
    *,
    prepared: dict[str, PreparedScores] | None = None,
) -> AnalysisContext:
    metadata = dataset.metadata
    settings = _settings(config, metadata.model_names)
    overrides = operating_points or {}
    if unknown := set(overrides).difference(metadata.model_names):
        raise ValueError(f"Operating point for unknown model(s): {sorted(unknown)!r}")
    rankings = {} if prepared is None else dict(prepared)
    masks = {}
    points = {}
    for model in metadata.models:
        name, scores = model.name, dataset.scores[model.name]
        if name not in rankings and model.kind == "prob":
            rankings[name] = prepare_scores(dataset.y, scores, dataset.ordinals)
        point = overrides.get(name) or default_point(
            name, model.kind, settings.threshold, settings.costs
        )
        if point.model != name or ((model.kind == "hard") != (point.method == "hard_label")):
            raise ValueError(f"Operating point is not applicable to {name!r}")
        points[name] = point
        masks[name] = decision_mask(scores, dataset.ordinals, point)
        if point.method == "capacity" and int(masks[name].sum()) != point.capacity_rows:
            raise ValueError("Capacity boundary does not describe this evaluation population")
    return AnalysisContext(dataset, settings, points, masks, rankings)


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
    operating_points: Mapping[str, OperatingPoint] | None = None,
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
        operating_points=operating_points,
    )


def analyze_dataset(
    dataset: AlignedDataset,
    *,
    config: EvalConfig | None = None,
    operating_points: Mapping[str, OperatingPoint] | None = None,
) -> EvaluationReport:
    """Compute a report from already validated, aligned observations."""
    return analyze_context(prepare_context(dataset, config, operating_points))


def analyze_context(context: AnalysisContext) -> EvaluationReport:
    dataset, settings = context.dataset, context.config
    metadata = dataset.metadata
    y = dataset.y
    total = len(y)
    confusions: dict[str, ConfusionCounts] = {}
    leaderboard: dict[str, dict[str, MetricEstimate]] = {}
    correctness: dict[str, bytes] = {}
    curves: dict[str, Curves] = {}
    sweeps: dict[str, tuple[SweepPoint, ...]] = {}
    calibrations: dict[str, dict[str, Calibration]] = {}
    trend_results: dict[str, Trends] = {}
    for model in metadata.models:
        name, kind = model.name, model.kind
        scores = dataset.scores[name]
        pred = context.masks[name]
        prepared = context.prepared.get(name)
        confusions[name], leaderboard[name], curves[name] = classify(
            y,
            scores,
            pred,
            kind=kind,
            costs=context.points[name].costs,
            prepared=prepared,
            objective=context.points[name].objective,
        )
        sweeps[name] = (
            sweep(prepared, costs=context.points[name].costs) if prepared is not None else ()
        )
        calibrations[name] = {
            "uniform": calibration(
                y, scores, kind=kind, strategy="uniform", bins=settings.calibration_bins
            ),
            "quantile": calibration(
                y, scores, kind=kind, strategy="quantile", bins=settings.calibration_bins
            ),
        }
        uniform = calibrations[name]["uniform"]
        leaderboard[name]["ece"] = MetricEstimate(
            metric_id="ece",
            value=uniform.ece,
            unit="fraction",
            direction="lower",
            support=total,
            denominator=total,
            reason=uniform.reason,
        )
        trend_results[name] = trends(y, scores, pred, dataset.times, kind=kind)
        correctness[name] = (y == pred).tobytes()

    report = EvaluationReport(
        metadata=metadata,
        config=settings,
        operating_points=context.points,
        leaderboard=leaderboard,
        confusions=confusions,
        curves=curves,
        sweeps=sweeps,
        calibration=calibrations,
        trends=trend_results,
        comparisons=(_build_comparison(correctness, *settings.default_pair),)
        if settings.default_pair is not None
        else (),
        privacy=SamplePrivacy(population_total=total, sample_cap=0, redacted=True),
    )
    report._correctness = correctness
    report._context = context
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
