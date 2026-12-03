"""Capture the exact version, decisions, and population selected in Live Mode."""

from collections.abc import Sequence

from ..config import SliceLens
from ..evaluation import AnalysisContext, analyze_context, prepare_context
from ..export.projection import project
from ..export.snapshot import render_html
from ..metrics.multiclass import multiclass_trends
from ..metrics.regression import regression_trends
from ..metrics.trends import trends
from ..models import (
    EvaluationReport,
    RowFilter,
    SliceRun,
    SnapshotState,
)


def capture_report(
    context: AnalysisContext,
    *,
    filters: Sequence[RowFilter] = (),
    model: str | None = None,
    pair: tuple[str, str] | None = None,
    lens: SliceLens | None = None,
    active_view: str = "overview",
    retuned: bool = False,
    sort_by: str | None = None,
    descending: bool = False,
    strategy: str = "uniform",
    period: str = "auto",
    previous_runs: Sequence[SliceRun] = (),
) -> EvaluationReport:
    settings = context.config
    cfg = settings.model_copy(
        update={
            "active_model": model or settings.active_model,
            "default_pair": pair or settings.default_pair,
            "slice_lens": lens or settings.slice_lens,
        }
    )
    ctx = prepare_context(context.dataset, cfg, context.points, prepared=context.prepared)
    report = analyze_context(ctx, retuned=retuned)
    captured = {(r.model, r.lens, r.pair, r.target_class): r for r in report.slice_runs}
    for prior in previous_runs:
        captured.setdefault((prior.model, prior.lens, prior.pair, prior.target_class), prior)
    saved = tuple(captured.values())
    report = report.model_copy(
        update={
            "slice_runs": saved,
            "slices": tuple(result for run in saved for result in run.results),
        }
    )
    if period != "auto":
        if ctx.dataset.metadata.task == "regression":
            report = report.model_copy(
                update={
                    "trends": {
                        m.name: regression_trends(
                            ctx.dataset.target_values,
                            ctx.dataset.scores[m.name],
                            ctx.dataset.times,
                            weights=ctx.dataset.weights,
                            period=period,
                        )
                        for m in ctx.dataset.metadata.models
                    }
                }
            )
        elif ctx.dataset.metadata.task == "multiclass":
            assert ctx.dataset.y_int is not None
            k_classes = len(ctx.dataset.metadata.class_labels)
            report = report.model_copy(
                update={
                    "trends": {
                        m.name: multiclass_trends(
                            ctx.dataset.y_int,
                            ctx.dataset.pred_int[m.name],
                            ctx.dataset.probs.get(m.name),
                            ctx.dataset.times,
                            num_classes=k_classes,
                            kind=m.kind,
                            period=period,
                            weights=ctx.dataset.weights,
                        )
                        for m in ctx.dataset.metadata.models
                    }
                }
            )
        else:
            report = report.model_copy(
                update={
                    "trends": {
                        m.name: trends(
                            ctx.dataset.y,
                            ctx.dataset.scores[m.name],
                            ctx.masks[m.name],
                            ctx.dataset.times,
                            kind=m.kind,
                            period=period,
                            weights=ctx.dataset.weights,
                        )
                        for m in ctx.dataset.metadata.models
                    }
                }
            )
    state = SnapshotState.model_validate(
        {
            "active_model": cfg.active_model,
            "pair": cfg.default_pair,
            "lens": cfg.slice_lens,
            "target_class": cfg.target_class,
            "active_view": active_view,
            "operating_points": ctx.points,
            "filters": tuple(filters),
            "sort_by": sort_by,
            "descending": descending,
            "retuned": retuned,
            "calibration_strategy": strategy,
            "calibration_bins": cfg.calibration_bins,
            "period": period,
        }
    )
    return project(report, ctx, filters=filters, state=state)


def capture(
    context: AnalysisContext,
    *,
    filters: Sequence[RowFilter] = (),
    model: str | None = None,
    pair: tuple[str, str] | None = None,
    lens: SliceLens | None = None,
    active_view: str = "overview",
    retuned: bool = False,
    fmt: str = "html",
    sort_by: str | None = None,
    descending: bool = False,
    strategy: str = "uniform",
    period: str = "auto",
    previous_runs: Sequence[SliceRun] = (),
) -> str:
    report = capture_report(
        context,
        filters=filters,
        model=model,
        pair=pair,
        lens=lens,
        active_view=active_view,
        retuned=retuned,
        sort_by=sort_by,
        descending=descending,
        strategy=strategy,
        period=period,
        previous_runs=previous_runs,
    )
    if fmt == "html":
        return render_html(report)
    if fmt == "json":
        return report.model_dump_json()
    if fmt == "markdown":
        return report.to_markdown()
    raise ValueError("format must be html, json, or markdown")
