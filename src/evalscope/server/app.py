"""Same-origin, token-bootstrapped live application. No remote docs or CDN assets."""

from __future__ import annotations

import html
import secrets
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any

import polars as pl
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import EvalConfig
from ..loader import load_dataset
from .local import LocalOnly, StudioHandle, serve
from .session import DatasetChanged, DatasetSession


def create_app(
    session: DatasetSession | None = None, *, port: int = 8421, token: str | None = None
) -> FastAPI:
    from .routes import router
    from .uploads import UploadStore

    launch_token = token or secrets.token_urlsafe(32)
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evalscope-analysis")
    query_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evalscope-interactive")
    uploads = UploadStore()

    @asynccontextmanager
    async def lifecycle(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            query_pool.shutdown(wait=True, cancel_futures=True)
            uploads.close()

    app = FastAPI(title="EvalScope Studio", lifespan=lifecycle, docs_url=None, redoc_url=None)
    app.state.session = session or DatasetSession()
    app.state.launch_token = launch_token
    app.state.analysis_pool = pool
    app.state.query_pool = query_pool
    app.state.uploads = uploads
    app.add_middleware(LocalOnly, port=port, token=launch_token)
    static = files("evalscope").joinpath("static", "live")

    async def invalid(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            {"detail": str(exc)}, status_code=409 if isinstance(exc, DatasetChanged) else 422
        )

    for error in (DatasetChanged, ValueError, OSError, pl.exceptions.PolarsError):
        app.add_exception_handler(error, invalid)
    app.include_router(router)

    @app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        page = static.joinpath("index.html").read_text(encoding="utf-8")
        meta = f'<meta name="evalscope-token" content="{html.escape(launch_token, quote=True)}">'
        return HTMLResponse(
            page.replace("</head>", meta + "</head>", 1),
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                ),
            },
        )

    app.mount("/", StaticFiles(directory=str(static)), name="studio-assets")
    return app


def launch(
    data: Any = None,
    *,
    port: int | None = None,
    no_open: bool = False,
    config: EvalConfig | None = None,
    **options: Any,
) -> StudioHandle:
    dataset = (
        load_dataset(data, **options)
        if data is not None or options.get("base") is not None
        else None
    )
    session = DatasetSession(dataset, config)
    return serve(lambda actual: create_app(session, port=actual), port=port, no_open=no_open)
