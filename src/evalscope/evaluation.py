"""Compose a public evaluation report from aligned binary predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .chartdata import Calibration, Curves, SweepPoint, Trends
from .config import EvalConfig
from .loader import AlignedDataset, load_dataset
from .metrics.calibration import calibration
from .metrics.classification import classify
from .metrics.comparison import (
    SINGLE_MODEL_REASON,
    compare_pair,
    reverse_comparison,
    sample_indices,
)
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
    SamplePrivacy,
    SliceRun,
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
    inference: bool = True,
    include_slices: bool = True,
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
        inference=inference,
        include_slices=include_slices,
    )


def analyze_dataset(
    dataset: AlignedDataset,
    *,
    config: EvalConfig | None = None,
    operating_points: Mapping[str, OperatingPoint] | None = None,
    inference: bool = True,
    include_slices: bool = True,
) -> EvaluationReport:
    """Compute a report from already validated, aligned observations."""
    return analyze_context(
        prepare_context(dataset, config, operating_points),
        inference=inference,
        include_slices=include_slices,
    )


def analyze_context(
    context: AnalysisContext,
    *,
    inference: bool = True,
    include_slices: bool = True,
    retuned: bool = False,
) -> EvaluationReport:
    """Build a report; bootstrap inference is conditional on the existing operating points."""
    from .metrics.bootstrap import bootstrap_metrics, summarize

    dataset, settings = context.dataset, context.config
    metadata = dataset.metadata
    y = dataset.y
    total = len(y)
    confusions: dict[str, ConfusionCounts] = {}
    leaderboard: dict[str, dict[str, MetricEstimate]] = {}
    correctness: dict[str, NDArray[np.bool_]] = {}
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
        correctness[name] = y == pred

    method = "stratified" if dataset.groups is None else "cluster"
    draws = bootstrap_metrics(context) if inference else None
    if draws is not None:
        for name, estimates in leaderboard.items():
            model_draws = draws[name]
            for metric_id, estimate in estimates.items():
                if (draw_series := model_draws.get(metric_id)) is not None:
                    estimates[metric_id] = summarize(
                        estimate,
                        draw_series,
                        level=settings.interval_level,
                        rounds=settings.bootstrap_rounds,
                        seed=settings.seed,
                        method=method,
                    )

    pairs = list(combinations(sorted(metadata.model_names), 2))
    if (active_pair := settings.default_pair) is not None:
        pairs.remove((min(active_pair), max(active_pair)))
        pairs.insert(0, active_pair)
    cap = settings.effective_sample_cap
    scatter_indices = sample_indices(total, cap, settings.seed)
    repeated_clusters = dataset.groups is not None and int(np.max(dataset.groups)) + 1 < total
    comparisons = tuple(
        compare_pair(
            context,
            leaderboard,
            correctness,
            a,
            b,
            draws=draws,
            method=method,
            scatter_indices=scatter_indices,
            clustered=repeated_clusters,
        )
        for a, b in pairs
    )
    slice_runs: tuple[SliceRun, ...] = ()
    if include_slices:
        from .metrics.slice_discovery import partition
        from .metrics.slices import run_slices

        assignment = partition(y, dataset.groups, settings.seed)
        main_run = run_slices(context, assignment=assignment, retuned=retuned)
        slice_runs = (main_run,)
        if settings.default_pair is not None and settings.slice_lens != "model_b_regression":
            regression = run_slices(
                context, lens="model_b_regression", assignment=assignment, retuned=retuned
            )
            slice_runs += (regression,)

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
        comparisons=comparisons,
        comparison_reason=None if pairs else SINGLE_MODEL_REASON,
        slice_runs=slice_runs,
        slices=tuple(result for run in slice_runs for result in run.results),
        privacy=SamplePrivacy(population_total=total, sample_cap=cap, redacted=cap == 0),
    )
    report._context = context
    return report


def _compare(report: EvaluationReport, model_a: str, model_b: str) -> PairedComparison:
    if report.metadata.model_names == (model_a,) and model_a == model_b:
        return PairedComparison(
            model_a=model_a, model_b=model_b, reason=report.comparison_reason or SINGLE_MODEL_REASON
        )
    if model_a == model_b or any(
        title not in report.metadata.model_names for title in (model_a, model_b)
    ):
        raise ValueError("comparison requires two distinct declared models")
    reversed_capture = None
    for captured in report.comparisons:
        if (captured.model_a, captured.model_b) == (model_a, model_b):
            return captured
        if report._context is not None and (captured.model_a, captured.model_b) == (
            model_b,
            model_a,
        ):
            reversed_capture = captured
    if reversed_capture is not None:
        return reverse_comparison(reversed_capture)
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
        "| Model | Accuracy | TP | FP | FN | TN |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in report.metadata.model_names:
        escaped = name.replace("\\", "\\\\").replace("|", r"\|").replace("<", "&lt;")
        escaped = " ".join(escaped.splitlines())
        counts = report.confusions[name]
        accuracy = report.leaderboard[name]["accuracy"].value
        lines.append(
            f"| {escaped} | {accuracy:.4g} | {counts['TP']} | {counts['FP']} "
            f"| {counts['FN']} | {counts['TN']} |"
        )
    return "\n".join([*lines, "", report.metadata.provenance_note, ""])


def launch(
    data: DataInput | None = None,
    *,
    port: int | None = None,
    no_open: bool = False,
    config: EvalConfig | None = None,
    **kwargs: object,
) -> StudioHandle:
    """Start the local studio; evaluation options are passed through unchanged."""
    from .server.app import launch as launch_local

    return launch_local(data, port=port, no_open=no_open, config=config, **kwargs)
