"""Loopback authority checks and listener lifecycle, independent of the dataset."""

from __future__ import annotations

import errno
import secrets
import socket
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import uvicorn
from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

TOKEN_HEADER = "X-EvalScope-Token"
LOOPBACK_AUTHORITIES = ("localhost", "127.0.0.1", "[::1]")


class LocalOnly:
    """Check authority *before* routing or parsing a local-file operation."""

    def __init__(self, app: ASGIApp, *, port: int, token: str) -> None:
        self.app = app
        self.token = token
        self.hosts = {f"{host}:{port}" for host in LOOPBACK_AUTHORITIES}
        if port == 80:
            self.hosts.update(LOOPBACK_AUTHORITIES)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            hosts = headers.getlist("host")
            host = hosts[0].lower() if len(hosts) == 1 else ""
            path = scope["path"].rstrip("/")
            protected = path in {"/api/dataset/inspect", "/api/dataset/load"} or path.startswith(
                "/api/export/"
            )
            origins = headers.getlist("origin")
            sites = headers.getlist("sec-fetch-site")
            tokens = headers.getlist(TOKEN_HEADER)
            if (
                host not in self.hosts
                or (origins and origins != [f"http://{host}"])
                or (sites and sites not in (["none"], ["same-origin"]))
                or (
                    protected
                    and (
                        len(tokens) != 1
                        or not secrets.compare_digest(tokens[0].encode(), self.token.encode())
                    )
                )
            ):
                await PlainTextResponse("Forbidden loopback request", status_code=403)(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)


@dataclass
class StudioHandle:
    url: str
    _server: uvicorn.Server
    _thread: threading.Thread

    def close(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=15)

    def wait(self) -> None:
        try:
            while self._thread.is_alive():
                self._thread.join(timeout=0.5)
        except KeyboardInterrupt:
            self.close()

    def __enter__(self) -> StudioHandle:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def serve(
    factory: Callable[[int], FastAPI], *, port: int | None = None, no_open: bool = False
) -> StudioHandle:
    """Reserve the actual socket before publishing a URL; explicit ports never drift."""
    if port is not None and not 0 <= port <= 65535:
        raise ValueError("port must be in [0, 65535]")
    with_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        for attempt in range(8421, 65536) if port is None else (port,):
            try:
                with_socket.bind(("127.0.0.1", attempt))
                break
            except OSError as exc:
                if port is not None or exc.errno != errno.EADDRINUSE:
                    raise
        else:
            raise OSError("No loopback port available")
        actual = int(with_socket.getsockname()[1])
        app = factory(actual)
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=actual, log_level="warning", proxy_headers=False
            )
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [with_socket]}, daemon=True, name="evalscope"
        )
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                server.should_exit = True
                raise RuntimeError("Local studio failed to start")
            time.sleep(0.01)
    except BaseException:
        with_socket.close()
        raise
    url = f"http://127.0.0.1:{actual}"
    if not no_open:
        webbrowser.open(url)
    return StudioHandle(url, server, thread)
