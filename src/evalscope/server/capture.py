"""Capture the exact version, decisions, and population selected in Live Mode."""

from collections.abc import Sequence

from ..config import SliceLens
from ..evaluation import AnalysisContext, analyze_context, prepare_context
from ..models import (
    ConfusionFilter,
    DisagreementFilter,
    EvaluationReport,
    RedactedFilter,
    RowFilter,
    SnapshotState,
)
from ..vertical import render_html
from .explorer import query_rows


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
    cohort = query_rows(
        ctx,
        filters,
        model=cfg.active_model,
        pair=cfg.default_pair,
        sort_by=sort_by,
        descending=descending,
        page_size=1,
    )
    share: list[RowFilter | RedactedFilter] = [
        item
        if cfg.effective_sample_cap or isinstance(item, (ConfusionFilter, DisagreementFilter))
        else RedactedFilter()
        for item in filters
    ]
    state = SnapshotState.model_validate(
        {
            "active_model": cfg.active_model,
            "pair": cfg.default_pair,
            "lens": cfg.slice_lens,
            "active_view": active_view,
            "operating_points": ctx.points,
            "filters": tuple(share),
            "matched": cohort.total,
            "sort_by": sort_by,
            "descending": descending,
            "retuned": retuned,
        }
    )
    return report.model_copy(update={"captured_state": state})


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
    )
    if fmt == "html":
        return render_html(report)
    if fmt == "json":
        return report.model_dump_json()
    if fmt == "markdown":
        return report.to_markdown()
    raise ValueError("format must be html, json, or markdown")
