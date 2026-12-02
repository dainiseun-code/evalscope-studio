"""Minimal live/offline transport for the initial public report contract."""

from __future__ import annotations

import os
import secrets
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .server.local import LocalOnly, StudioHandle, serve

if TYPE_CHECKING:
    from .models import EvaluationReport


def write_atomic(path: str | Path, content: str) -> None:
    target = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=target.parent,
        prefix=".evalscope-",
        suffix=".tmp",
        delete=False,
        mode="w",
        encoding="utf-8",
    ) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def write_html(report: EvaluationReport, path: str | Path) -> None:
    from .models import EvalSnapshot

    resource = files("evalscope").joinpath("static", "snapshot.html")
    template = resource.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="evalscope-snapshot">{}</script>'
    if template.count(marker) != 1:
        raise RuntimeError("Snapshot build is missing its single JSON slot")
    payload = EvalSnapshot(report=report).model_dump_json().replace("<", "\\u003c")
    write_atomic(path, template.replace(marker, marker.replace("{}", payload)))


def make_app(report: EvaluationReport | None, port: int) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None)
    app.add_middleware(LocalOnly, port=port, token=secrets.token_urlsafe(32))
    version = secrets.token_hex(8) if report is not None else None

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return {"dataset_version": version, "metadata": report.metadata if report else None}

    @app.post("/api/overview")
    def overview(request: dict[str, Any]) -> Any:
        if report is None or request.get("dataset_version") != version:
            raise HTTPException(409, "Dataset changed or not loaded; refresh state")
        return report

    app.mount(
        "/", StaticFiles(directory=str(files("evalscope").joinpath("static", "live")), html=True)
    )
    return app


def launch(
    data: Any = None, *, port: int | None = None, no_open: bool = False, **kwargs: Any
) -> StudioHandle:
    from .evaluation import evaluate

    report = evaluate(data, **kwargs) if data is not None or "base" in kwargs else None
    return serve(lambda actual: make_app(report, actual), port=port, no_open=no_open)
