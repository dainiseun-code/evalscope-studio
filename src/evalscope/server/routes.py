"""Typed HTTP adapters over the shared evaluation and export services."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import Executor
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, TypeVar, cast

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import FileResponse
from starlette.types import Receive, Scope, Send

from ..chartdata import Calibration
from ..config import EvalConfig, SliceLens
from ..evaluation import AnalysisContext, analyze_context
from ..inspection import InspectResult, inspect_dataset
from ..loader import load_dataset
from ..metrics.calibration import calibration
from ..metrics.classification import HARD_REASON
from ..metrics.multiclass import multiclass_evaluate
from ..metrics.regression import regression_trends
from ..metrics.slice_discovery import partition
from ..metrics.slices import run_slices
from ..metrics.thresholds import SolveResult, solve
from ..metrics.trends import trends
from ..models import EvaluationReport, SliceRun
from . import capture, explorer
from .example import preset_inputs
from .requests import (
    CalibrationRequest,
    CalibrationResponse,
    Capabilities,
    CompareResponse,
    ContextRequest,
    InspectRequest,
    LoadRequest,
    OverviewRequest,
    OverviewResponse,
    RowSelection,
    RowsExportRequest,
    RowsRequest,
    SlicesResponse,
    SnapshotRequest,
    StateResponse,
    ThresholdRequest,
    ThresholdResponse,
)
from .session import DatasetSession, LoadedDataset
from .uploads import UploadStore

if TYPE_CHECKING:
    from ..loader import ModelFile

router = APIRouter(prefix="/api")
_T = TypeVar("_T")
_PROVENANCE = "Use held-out or out-of-fold predictions for evaluation."
_PRIVATE_HEADERS = {"Cache-Control": "no-store"}
_MULTIPART_MARGIN = 64 * 1024
_CONTEXT_FIELDS = (
    "costs",
    "fdr",
    "seed",
    "threshold",
    "calibration_bins",
    "bootstrap_rounds",
    "inference_rounds",
    "interval_level",
    "max_slice_depth",
    "min_slice_support",
    "min_verification_groups",
)
_ROWS_TYPES = {"csv": "text/csv", "parquet": "application/vnd.apache.parquet"}
_SNAPSHOT_TYPES = {
    "html": ("text/html", "html"),
    "json": ("application/json", "json"),
    "markdown": ("text/markdown", "md"),
}


class RowsResponse(explorer.RowsResult):
    dataset_version: str


def _session(req: Request) -> DatasetSession:
    return cast(DatasetSession, req.app.state.session)


def _uploads(req: Request) -> UploadStore:
    return cast(UploadStore, req.app.state.uploads)


def _submit(req: Request, fn: Callable[[], _T]) -> asyncio.Future[_T]:
    executor = cast(Executor, req.app.state.analysis_pool)
    return asyncio.get_running_loop().run_in_executor(executor, fn)


async def _pinned(
    req: Request,
    dataset_version: str,
    fn: Callable[[LoadedDataset], _T],
    *,
    interactive: bool = False,
) -> _T:
    session = _session(req)
    view = session.pin(dataset_version)
    if interactive:
        result = await asyncio.get_running_loop().run_in_executor(
            req.app.state.query_pool, fn, view
        )
    else:
        result = await _submit(req, partial(fn, view))
    session.ensure_current(view)
    return result


def _state(view: LoadedDataset | None) -> StateResponse:
    if view is None:
        return StateResponse(
            dataset_version=None,
            metadata=None,
            config=None,
            status="setup",
            provenance_note=_PROVENANCE,
            capabilities=Capabilities(),
        )
    metadata = view.dataset.metadata
    return StateResponse(
        dataset_version=view.version,
        metadata=metadata,
        config=view.config,
        status="loaded",
        provenance_note=metadata.provenance_note,
        capabilities=Capabilities(
            probability_models=tuple(
                m.name for m in metadata.models if m.kind in ("prob", "multiclass_prob")
            ),
            model_comparison=len(metadata.model_names) > 1,
            slices=bool(view.dataset.features),
            trends=metadata.time_col is not None,
            row_export=True,
            snapshot_export=True,
        ),
    )


@router.get("/state")
async def state(request: Request, response: Response) -> StateResponse:
    response.headers.update(_PRIVATE_HEADERS)
    return _state(_session(request).current)


class _BodyTooLarge(MultiPartException):
    pass


async def _bounded_body(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    declared = request.headers.get("content-length")
    if declared is not None and int(declared) > limit:
        raise _BodyTooLarge("The upload exceeds the maximum request size.")
    received = 0
    async for block in request.stream():
        received += len(block)
        if received > limit:
            raise _BodyTooLarge("The upload exceeds the maximum request size.")
        yield block


def _inspect_upload(store: UploadStore, file: UploadFile, name: str) -> InspectResult:
    handle = store.store(file.file, name, size=file.size)
    try:
        with store.lease(handle) as path:
            result = inspect_dataset(path)
    except BaseException:
        store.discard(handle)
        raise
    return result.model_copy(update={"upload_handle": handle, "display_name": name})


_INSPECT_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {"schema": InspectRequest.model_json_schema()},
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            },
        },
    }
}


@router.post("/dataset/inspect", openapi_extra=_INSPECT_BODY)
async def inspect(request: Request, response: Response) -> InspectResult:
    response.headers.update(_PRIVATE_HEADERS)
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media == "application/json":
        try:
            raw = b"".join([chunk async for chunk in _bounded_body(request, _MULTIPART_MARGIN)])
            body = InspectRequest.model_validate_json(raw)
        except _BodyTooLarge as error:
            raise HTTPException(413, error.message) from error
        except ValidationError as error:
            raise HTTPException(422, "Provide an explicit local CSV or Parquet path.") from error
        return await _submit(request, partial(inspect_dataset, body.path))
    if media != "multipart/form-data":
        raise HTTPException(422, "Provide a JSON path or one multipart CSV/Parquet file.")

    store = _uploads(request)
    parser = MultiPartParser(
        request.headers,
        _bounded_body(request, store.max_upload_bytes + _MULTIPART_MARGIN),
        max_files=1,
        max_fields=0,
    )
    try:
        form = await parser.parse()
    except _BodyTooLarge as error:
        raise HTTPException(413, error.message) from error
    except MultiPartException as error:
        raise HTTPException(422, f"Invalid upload: {error.message}") from error
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.filename:
            raise HTTPException(422, "Upload one CSV or Parquet file in the 'file' field.")
        if file.size is not None and file.size > store.max_upload_bytes:
            raise HTTPException(413, "The uploaded file exceeds the size limit.")
        name = file.filename.replace("\\", "/").rsplit("/", 1)[-1]
        return await _submit(request, partial(_inspect_upload, store, file, name))
    finally:
        await form.close()


def _load(session: DatasetSession, store: UploadStore, body: LoadRequest) -> LoadedDataset:
    try:
        if body.preset is not None:
            frame, preset_options = preset_inputs(body.preset)
            options = dict(preset_options)
            options.setdefault("display_name", body.preset)
            preset_config = options.pop("config", None)
            cfg = body.config
            if cfg is None and preset_config is not None:
                cfg = EvalConfig.model_validate(preset_config)
            if body.splitlint_report is not None:
                options["splitlint_report"] = body.splitlint_report
            return session.replace(load_dataset(frame, **options), cfg)

        assert body.y_true is not None
        kwargs: dict[str, Any] = {
            "y_true": body.y_true,
            "id_col": body.id_col,
            "group_col": body.group_col,
            "time_col": body.time_col,
            "weight_col": body.weight_col,
            "task": body.task,
            "exclude_cols": body.exclude_cols,
            "pos_label": body.pos_label,
            "class_labels": body.class_labels,
            "splitlint_report": body.splitlint_report,
        }
        cfg = body.config
        if body.task in ("regression", "multiclass"):
            if cfg is None:
                cfg = EvalConfig(task=body.task)
            elif cfg.task != body.task:
                cfg = cfg.model_copy(update={"task": body.task})
        if body.base is not None:
            assert body.model_files is not None
            files: dict[str, ModelFile] = {
                model: (
                    spec
                    if isinstance(spec, str)
                    else (
                        cast(str, spec[0]),
                        tuple(spec[1]) if isinstance(spec[1], list) else spec[1],
                    )
                )
                for model, spec in body.model_files.items()
            }
            dataset = load_dataset(base=body.base, model_files=files, **kwargs)
        elif body.upload_handle is not None:
            with store.lease(body.upload_handle) as path:
                dataset = load_dataset(
                    path,
                    models=body.models,
                    display_name=store.display_name(body.upload_handle),
                    **kwargs,
                )
        else:
            dataset = load_dataset(body.path, models=body.models, **kwargs)
        current = session.replace(dataset, cfg)
        if body.upload_handle is not None:
            store.discard(body.upload_handle)
        return current
    except TypeError as error:
        raise ValueError(str(error)) from error


@router.post("/dataset/load")
async def load(request: Request, body: LoadRequest, response: Response) -> StateResponse:
    response.headers.update(_PRIVATE_HEADERS)
    session = _session(request)
    view = await _submit(request, partial(_load, session, _uploads(request), body))
    session.ensure_current(view)
    return _state(view)


def _context(
    view: LoadedDataset, body: ContextRequest, *, privacy: SnapshotRequest | None = None
) -> AnalysisContext:
    updates: dict[str, Any] = {
        field: value for field in _CONTEXT_FIELDS if (value := getattr(body, field)) is not None
    }
    if body.model is not None:
        updates["active_model"] = body.model
    if body.ordered_pair is not None:
        updates["default_pair"] = body.ordered_pair
    if body.lens is not None:
        updates["slice_lens"] = body.lens
    if body.target_class is not None:
        updates["target_class"] = body.target_class
    if privacy is not None:
        if privacy.max_sample_rows is not None:
            updates["max_sample_rows"] = privacy.max_sample_rows
        if privacy.no_samples:
            updates["no_samples"] = True
    config = view.config.model_copy(update=updates)
    points = dict(body.points)
    if body.costs is not None:
        points = {name: pt.model_copy(update={"costs": body.costs}) for name, pt in points.items()}
    return view.context(config, points)


def _key(context: AnalysisContext) -> tuple[str, tuple[tuple[str, str], ...]]:
    return (
        context.config.model_dump_json(),
        tuple((name, point.model_dump_json()) for name, point in sorted(context.points.items())),
    )


def _selection_key(body: RowSelection) -> tuple[tuple[str, ...], str | None, str | None, bool]:
    return (
        tuple(f.model_dump_json() for f in body.filters),
        body.model,
        body.sort_by,
        body.descending,
    )


def _active(context: AnalysisContext) -> str:
    assert context.config.active_model is not None
    return context.config.active_model


def _report(
    view: LoadedDataset,
    context: AnalysisContext,
    *,
    inference: bool = True,
    include_slices: bool = True,
    retuned: bool = False,
) -> EvaluationReport:
    report = view.cached(
        "overview",
        (_key(context), inference, include_slices, retuned and include_slices),
        lambda: analyze_context(
            context, inference=inference, include_slices=include_slices, retuned=retuned
        ),
    )
    for item in report.slice_runs:
        view.remember_run(context, item, retuned)
    return report


def _slice(
    view: LoadedDataset,
    context: AnalysisContext,
    *,
    lens: SliceLens,
    retuned: bool,
) -> SliceRun:
    def run() -> SliceRun:
        task = context.dataset.metadata.task
        target = (
            context.dataset.target_values
            if task == "regression"
            else context.dataset.y_int
            if task == "multiclass"
            else context.dataset.y
        )
        assert target is not None
        assignment = view.cached(
            "partition",
            (context.config.seed, task),
            lambda: partition(target, context.dataset.groups, context.config.seed, task=task),
        )
        return run_slices(
            context,
            lens=lens,
            target_class=context.config.target_class,
            assignment=assignment,
            retuned=retuned,
        )

    result = view.cached("slices", (_key(context), lens, context.config.target_class, retuned), run)
    view.remember_run(context, result, retuned)
    return result


@router.post("/overview")
async def overview(request: Request, body: OverviewRequest) -> OverviewResponse:
    def work(view: LoadedDataset) -> OverviewResponse:
        report = _report(
            view,
            _context(view, body),
            inference=body.inference,
            include_slices=body.include_slices,
            retuned=body.retuned,
        )
        return OverviewResponse(dataset_version=view.version, **report.model_dump())

    return await _pinned(request, body.dataset_version, work)


@router.post("/threshold/solve")
async def threshold(request: Request, body: ThresholdRequest) -> ThresholdResponse:
    def work(view: LoadedDataset) -> ThresholdResponse:
        context = _context(view, body)
        if context.dataset.metadata.task in ("regression", "multiclass"):
            return ThresholdResponse(
                dataset_version=view.version,
                point=None,
                achieved=None,
                alert_count=None,
                reason="Threshold optimization is only applicable to binary probability models.",
            )
        name = _active(context)
        prepared = context.prepared.get(name)
        point = context.points[name]
        objective = body.objective
        method = body.method
        if objective is not None and method in ("min_cost", "max_payoff"):
            method = "max_payoff" if objective == "payoff" else "min_cost"

        def compute() -> SolveResult:
            if prepared is None:
                return SolveResult(point=None, achieved=None, alert_count=None, reason=HARD_REASON)
            result = solve(
                name,
                prepared,
                method,
                costs=point.costs,
                floor=body.floor,
                capacity_percent=body.capacity_percent,
            )
            if objective is not None and result.point is not None:
                result = result.model_copy(
                    update={"point": result.point.model_copy(update={"objective": objective})}
                )
            return result

        result = view.cached(
            "threshold",
            (
                name,
                method,
                objective,
                point.costs.model_dump_json(),
                body.floor,
                body.capacity_percent,
            ),
            compute,
        )
        return ThresholdResponse(dataset_version=view.version, **result.model_dump())

    return await _pinned(request, body.dataset_version, work)


@router.post("/calibration")
async def reliability(request: Request, body: CalibrationRequest) -> CalibrationResponse:
    def work(view: LoadedDataset) -> CalibrationResponse:
        context = _context(view, body)

        def compute() -> CalibrationResponse:
            dataset = context.dataset
            name = _active(context)
            if dataset.metadata.task == "regression":
                return CalibrationResponse(
                    dataset_version=view.version,
                    calibration=Calibration(
                        strategy=body.strategy,
                        reason="Calibration is only applicable to binary probability models.",
                    ),
                    trends=regression_trends(
                        dataset.target_values,
                        dataset.scores[name],
                        dataset.times,
                        weights=dataset.weights,
                        period=body.period,
                    ),
                    biases=(),
                )
            if dataset.metadata.task == "multiclass":
                assert dataset.y_int is not None
                model_meta = next(m for m in dataset.metadata.models if m.name == name)
                mc_bundle = multiclass_evaluate(
                    dataset.y_int,
                    dataset.pred_int[name],
                    dataset.probs.get(name),
                    dataset.metadata.class_labels,
                    kind=model_meta.kind,
                    weights=dataset.weights,
                    calibration_strategy=body.strategy,
                    calibration_bins=context.config.calibration_bins,
                    times=dataset.times,
                    period=body.period,
                )
                conf_cal = mc_bundle.calibration.confidence or Calibration(
                    strategy=body.strategy,
                    reason="Hard predictions only — per-class probabilities required.",
                )
                return CalibrationResponse(
                    dataset_version=view.version,
                    calibration=conf_cal,
                    multiclass_calibration=mc_bundle.calibration,
                    trends=mc_bundle.trends,
                    biases=(),
                )
            y, scores = dataset.y, dataset.scores[name]
            kind = "prob" if name in context.prepared else "hard"
            fitted = calibration(
                y,
                scores,
                kind=kind,
                strategy=body.strategy,
                bins=context.config.calibration_bins,
                weights=dataset.weights,
            )
            time = trends(
                y,
                scores,
                context.masks[name],
                dataset.times,
                kind=kind,
                period=body.period,
                weights=dataset.weights,
            )
            run = (
                _slice(view, context, lens=context.config.slice_lens, retuned=body.retuned)
                if kind == "prob" and dataset.features
                else None
            )
            biases = (
                tuple(item for item in run.results if item.calibration_bias is not None)
                if run is not None and run.model == name
                else ()
            )
            return CalibrationResponse(
                dataset_version=view.version, calibration=fitted, trends=time, biases=biases
            )

        return view.cached(
            "calibration", (_key(context), body.strategy, body.period, body.retuned), compute
        )

    return await _pinned(request, body.dataset_version, work)


@router.post("/compare")
async def compare(request: Request, body: ContextRequest) -> CompareResponse:
    def work(view: LoadedDataset) -> CompareResponse:
        context = _context(view, body)
        # Paired statistics for all unordered pairs share one bootstrap across choices
        # of model, direction, and slice lens. The regression lens remains order-specific.
        first = next(iter(context.points))
        names = tuple(context.points)
        canonical = replace(
            context,
            config=context.config.model_copy(
                update={
                    "active_model": first,
                    "default_pair": (names[0], names[1]) if len(names) > 1 else None,
                    "slice_lens": "overall_error",
                }
            ),
        )
        report = _report(view, canonical, include_slices=False)
        pair = context.config.default_pair or (first, first)
        return CompareResponse(
            dataset_version=view.version,
            comparison=report.compare(*pair),
            regression=_slice(view, context, lens="model_b_regression", retuned=body.retuned),
        )

    return await _pinned(request, body.dataset_version, work)


@router.post("/slices")
async def slices(request: Request, body: ContextRequest) -> SlicesResponse:
    def work(view: LoadedDataset) -> SlicesResponse:
        context = _context(view, body)
        return SlicesResponse(
            dataset_version=view.version,
            run=_slice(view, context, lens=context.config.slice_lens, retuned=body.retuned),
        )

    return await _pinned(request, body.dataset_version, work)


@router.post("/rows")
async def rows(request: Request, body: RowsRequest) -> RowsResponse:
    def work(view: LoadedDataset) -> RowsResponse:
        context = _context(view, body)
        result = view.cached(
            "rows",
            (_key(context), _selection_key(body), body.page, body.page_size),
            lambda: explorer.query_rows(
                context,
                body.filters,
                model=body.model,
                pair=context.config.default_pair,
                page=body.page,
                page_size=body.page_size,
                sort_by=body.sort_by,
                descending=body.descending,
            ),
        )
        return RowsResponse(dataset_version=view.version, **result.model_dump())

    return await _pinned(request, body.dataset_version, work, interactive=True)


def _write_rows(view: LoadedDataset, body: RowsExportRequest) -> Path:
    context = _context(view, body)
    frame = explorer.filtered_frame(
        context,
        body.filters,
        model=body.model,
        pair=context.config.default_pair,
        sort_by=body.sort_by,
        descending=body.descending,
    )
    with NamedTemporaryFile(prefix="evalscope-rows-", suffix=f".{body.format}", delete=False) as f:
        path = Path(f.name)
    try:
        if body.format == "csv":
            frame.write_csv(path)
        else:
            frame.write_parquet(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


class _Download(FileResponse):
    """Keep the temporary export until ASGI has sent it, even on client disconnect."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            Path(self.path).unlink(missing_ok=True)


def _remove_undelivered(future: asyncio.Future[Path]) -> None:
    if not future.cancelled() and future.exception() is None:
        future.result().unlink(missing_ok=True)


@router.post("/export/rows", response_class=FileResponse)
async def export_rows(request: Request, body: RowsExportRequest) -> FileResponse:
    session = _session(request)
    view = session.pin(body.dataset_version)
    task = _submit(request, partial(_write_rows, view, body))
    try:
        path = await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(_remove_undelivered)
        raise
    try:
        session.ensure_current(view)
        return _Download(
            path,
            filename=f"evalscope-rows.{body.format}",
            media_type=_ROWS_TYPES[body.format],
            headers=_PRIVATE_HEADERS,
        )
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@router.post("/export/snapshot", response_class=Response)
async def export_snapshot(request: Request, body: SnapshotRequest) -> Response:
    fmt = "markdown" if body.format == "md" else body.format

    def work(view: LoadedDataset) -> str:
        context = _context(view, body, privacy=body)
        runs = view.saved_runs(context, body.retuned)
        return view.cached(
            "snapshot",
            (
                _key(context),
                _selection_key(body),
                body.active_view,
                fmt,
                body.retuned,
                body.strategy,
                body.period,
                tuple((r.model, r.lens, r.pair, r.target_class) for r in runs),
            ),
            lambda: capture.capture(
                context,
                filters=body.filters,
                model=context.config.active_model,
                pair=context.config.default_pair,
                lens=context.config.slice_lens,
                active_view=body.active_view,
                retuned=body.retuned,
                fmt=fmt,
                sort_by=body.sort_by,
                descending=body.descending,
                strategy=body.strategy,
                period=body.period,
                previous_runs=runs,
            ),
        )

    content = await _pinned(request, body.dataset_version, work)
    media, extension = _SNAPSHOT_TYPES[fmt]
    return Response(
        content,
        media_type=media,
        headers={
            **_PRIVATE_HEADERS,
            "Content-Disposition": f'attachment; filename="evalscope-report.{extension}"',
        },
    )
