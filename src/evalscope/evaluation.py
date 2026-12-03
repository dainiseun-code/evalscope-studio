"""Compose a public evaluation report from aligned binary predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .chartdata import Calibration, Curves, ParitySummary, ResidualQQ, SweepPoint, Trends
from .config import EvalConfig, TaskKind
from .loader import AlignedDataset, load_dataset
from .metrics.calibration import calibration
from .metrics.classification import classify
from .metrics.comparison import (
    SINGLE_MODEL_REASON,
    compare_pair,
    reverse_comparison,
    sample_indices,
)
from .metrics.multiclass import multiclass_evaluate
from .metrics.regression import regress, regression_trends
from .metrics.thresholds import PreparedScores, decision_mask, default_point, prepare_scores, sweep
from .metrics.trends import trends
from .models import (
    ConfusionCounts,
    EvaluationReport,
    Label,
    MetricEstimate,
    MulticlassCalibration,
    MulticlassConfusion,
    OperatingPoint,
    PairedComparison,
    PathInput,
    PerClassMetrics,
    SamplePrivacy,
    SchemaVersion,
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
        name = model.name
        if metadata.task == "regression":
            scores = dataset.scores[name]
            point = overrides.get(name) or OperatingPoint(
                model=name, method="continuous", decision_rule="identity", costs=settings.costs
            )
            if point.model != name or point.method != "continuous":
                raise ValueError(f"Operating point is not applicable to regression model {name!r}")
            points[name] = point
            masks[name] = np.zeros(len(scores), dtype=np.bool_)
            continue
        if metadata.task == "multiclass":
            assert dataset.y_int is not None
            expected: Literal["multiclass_argmax", "multiclass_hard"] = (
                "multiclass_argmax" if model.kind == "multiclass_prob" else "multiclass_hard"
            )
            point = overrides.get(name) or OperatingPoint(
                model=name, method=expected, decision_rule="identity", costs=settings.costs
            )
            if point.model != name or point.method != expected:
                raise ValueError(f"Operating point is not applicable to multiclass model {name!r}")
            points[name] = point
            masks[name] = np.zeros(len(dataset.y_int), dtype=np.bool_)
            continue
        scores = dataset.scores[name]
        if name not in rankings and model.kind == "prob":
            rankings[name] = prepare_scores(
                dataset.y, scores, dataset.ordinals, weights=dataset.weights
            )
        point = overrides.get(name) or default_point(
            name, model.kind, settings.threshold, settings.costs
        )
        if point.model != name or ((model.kind == "hard") != (point.method == "hard_label")):
            raise ValueError(f"Operating point is not applicable to {name!r}")
        points[name] = point
        masks[name] = decision_mask(scores, dataset.ordinals, point)
        if point.method == "capacity" and int(masks[name].sum()) != point.capacity_rows:
            raise ValueError("Capacity boundary does not describe this evaluation population")
    if settings.task != metadata.task:
        settings = settings.model_copy(update={"task": metadata.task})
    return AnalysisContext(dataset, settings, points, masks, rankings)


def evaluate(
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
    task: TaskKind | None = None,
    display_name: str | None = None,
    splitlint_report: PathInput | None = None,
    config: EvalConfig | None = None,
    operating_points: Mapping[str, OperatingPoint] | None = None,
    inference: bool = True,
    include_slices: bool = True,
) -> EvaluationReport:
    """Evaluate ordered binary, regression, or multiclass predictions without starting a server."""
    from .export.projection import project

    resolved_task: TaskKind = task or (config.task if config is not None else "binary")
    report = analyze_dataset(
        load_dataset(
            data,
            y_true=y_true,
            models=models,
            base=base,
            model_files=model_files,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            weight_col=weight_col,
            exclude_cols=exclude_cols,
            pos_label=pos_label,
            class_labels=class_labels,
            task=resolved_task,
            display_name=display_name,
            splitlint_report=splitlint_report,
        ),
        config=config,
        operating_points=operating_points,
        inference=inference,
        include_slices=include_slices,
    )
    assert report._context is not None
    portable = project(report, report._context)
    # The live Python result can still answer oriented follow-ups. PrivateAttr is
    # excluded from both serializers and explicitly removed when pickled.
    portable._context = report._context
    return portable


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
    task = metadata.task
    weights = dataset.weights
    y = dataset.y
    y_target = dataset.target_values
    total = len(y_target)
    cap = settings.effective_sample_cap
    scatter_indices = sample_indices(total, cap, settings.seed)
    confusions: dict[str, ConfusionCounts] = {}
    multiclass_confusions: dict[str, MulticlassConfusion] = {}
    per_class: dict[str, tuple[PerClassMetrics, ...]] = {}
    multiclass_calibrations: dict[str, MulticlassCalibration] = {}
    leaderboard: dict[str, dict[str, MetricEstimate]] = {}
    correctness: dict[str, NDArray[np.bool_]] = {}
    curves: dict[str, Curves] = {}
    sweeps: dict[str, tuple[SweepPoint, ...]] = {}
    calibrations: dict[str, dict[str, Calibration]] = {}
    trend_results: dict[str, Trends] = {}
    parities: dict[str, ParitySummary] = {}
    qq_results: dict[str, ResidualQQ] = {}
    for model in metadata.models:
        name, kind = model.name, model.kind
        if task == "regression":
            scores = dataset.scores[name]
            leaderboard[name], parities[name], qq_results[name] = regress(
                y_target, scores, weights=weights, scatter_indices=scatter_indices
            )
            trend_results[name] = regression_trends(
                y_target, scores, dataset.times, weights=weights
            )
            correctness[name] = np.zeros(total, dtype=np.bool_)
            continue
        if task == "multiclass":
            assert dataset.y_int is not None
            mc_bundle = multiclass_evaluate(
                dataset.y_int,
                dataset.pred_int[name],
                dataset.probs.get(name),
                metadata.class_labels,
                kind=kind,
                weights=weights,
                calibration_strategy="uniform",
                calibration_bins=settings.calibration_bins,
                times=dataset.times,
            )
            multiclass_confusions[name] = mc_bundle.confusion
            leaderboard[name] = mc_bundle.leaderboard
            per_class[name] = mc_bundle.per_class
            multiclass_calibrations[name] = mc_bundle.calibration
            trend_results[name] = mc_bundle.trends
            correctness[name] = dataset.pred_int[name] == dataset.y_int
            continue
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
            weights=weights,
        )
        sweeps[name] = (
            sweep(prepared, costs=context.points[name].costs) if prepared is not None else ()
        )
        calibrations[name] = {
            "uniform": calibration(
                y,
                scores,
                kind=kind,
                strategy="uniform",
                bins=settings.calibration_bins,
                weights=weights,
            ),
            "quantile": calibration(
                y,
                scores,
                kind=kind,
                strategy="quantile",
                bins=settings.calibration_bins,
                weights=weights,
            ),
        }
        uniform = calibrations[name]["uniform"]
        w_total = float(np.sum(weights)) if weights is not None else None
        leaderboard[name]["ece"] = MetricEstimate(
            metric_id="ece",
            value=uniform.ece,
            unit="fraction",
            direction="lower",
            support=total,
            denominator=total,
            weighted_support=w_total,
            weighted_denominator=w_total,
            reason=uniform.reason,
        )
        trend_results[name] = trends(y, scores, pred, dataset.times, kind=kind, weights=weights)
        correctness[name] = y == pred

    if task == "regression":
        method = "row" if dataset.groups is None else "cluster"
    else:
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

        truth_split = (
            y_target if task == "regression" else dataset.y_int if task == "multiclass" else y
        )
        assert truth_split is not None
        assignment = partition(truth_split, dataset.groups, settings.seed, task=task)
        main_run = run_slices(context, assignment=assignment, retuned=retuned)
        slice_runs = (main_run,)
        if settings.default_pair is not None and settings.slice_lens != "model_b_regression":
            regression = run_slices(
                context, lens="model_b_regression", assignment=assignment, retuned=retuned
            )
            slice_runs += (regression,)

    schema_ver: SchemaVersion = (
        "2.0"
        if task == "multiclass"
        else ("1.1" if (task == "regression" or metadata.weight_col is not None) else "1.0")
    )
    report = EvaluationReport(
        schema_version=schema_ver,
        metadata=metadata,
        config=settings,
        operating_points=context.points,
        leaderboard=leaderboard,
        confusions=confusions,
        multiclass_confusions=multiclass_confusions,
        per_class=per_class,
        multiclass_calibration=multiclass_calibrations,
        curves=curves,
        sweeps=sweeps,
        calibration=calibrations,
        trends=trend_results,
        parity=parities,
        residual_qq=qq_results,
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
