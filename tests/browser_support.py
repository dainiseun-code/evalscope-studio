"""Reusable real Chromium and offline-traffic guards for artifact gates."""

from __future__ import annotations

import gzip
import json
import os
import platform
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Page

_PAYLOAD = re.compile(
    r'<script\b(?=[^>]*\bid=["\']evalscope-snapshot["\'])[^>]*>(.*?)</script\s*>',
    re.DOTALL | re.IGNORECASE,
)
_NETWORK = re.compile(r"^(?:https?|wss?)://", re.IGNORECASE)
_TRACE_JS = """
(() => {
  const attempts = [];
  Object.defineProperty(globalThis, '__evalscopeTestNetwork', {value: attempts});
  const record = (kind, input) => {
    let url;
    try { url = new URL(input?.url ?? input, globalThis.location.href).href; }
    catch { return; }
    if (/^(https?|wss?):/i.test(url)) attempts.push([kind, url]);
  };
  const wrap = (obj, key, urlIndex = 0) => {
    if (typeof obj?.[key] !== 'function') return;
    obj[key] = new Proxy(obj[key], {
      apply(fn, self, args) {
        record(key, args[urlIndex]);
        return Reflect.apply(fn, self, args);
      },
      construct(fn, args, target) {
        record(key, args[urlIndex]);
        return Reflect.construct(fn, args, target);
      },
    });
  };
  wrap(globalThis, 'fetch');
  wrap(globalThis, 'WebSocket');
  wrap(globalThis, 'EventSource');
  wrap(XMLHttpRequest.prototype, 'open', 1);
  wrap(Navigator.prototype, 'sendBeacon');
  addEventListener('securitypolicyviolation', event => record('CSP', event.blockedURI));
})();
"""
_COPY_FALLBACK_JS = """
(() => {
  const trace = { attempts: 0, fallback: [] };
  Object.defineProperty(window, '__evalscopeTestClipboard', {value: trace});
  Object.defineProperty(navigator, 'clipboard', {
    configurable: true,
    value: { writeText() {
      trace.attempts++;
      return Promise.reject(new DOMException('Clipboard denied by test', 'NotAllowedError'));
    }},
  });
  const original = document.execCommand.bind(document);
  document.execCommand = function(command, ...rest) {
    if (command === 'copy') {
      const field = document.activeElement;
      trace.fallback.push(field?.value ?? String(getSelection()));
    }
    return original(command, ...rest);
  };
})();
"""


def embedded_snapshot(source: str) -> tuple[str, dict[str, Any]]:
    """Extract exactly one public JSON envelope from an HTML artifact."""
    matches = _PAYLOAD.findall(source)
    assert len(matches) == 1, f"expected one embedded snapshot, got {len(matches)}"
    return matches[0], json.loads(matches[0])


def artifact_size(path: Path) -> tuple[int, int]:
    """On-disk and deterministic gzip byte counts, not transfer estimates."""
    raw = path.read_bytes()
    return len(raw), len(gzip.compress(raw, mtime=0))


def _local_chromium() -> Path | None:
    configured = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            pytest.fail(f"PLAYWRIGHT_CHROMIUM_EXECUTABLE is not executable: {path}")
        return path
    if platform.system() == "Darwin":
        root = Path.home() / "Library" / "Caches" / "ms-playwright" / "chromium_headless_shell-1254"
        candidates = sorted(root.glob("chrome-headless-shell-mac-*/chrome-headless-shell"))
        # Avoid choosing an Intel shell first on arm64 when both are present.
        arch = "arm64" if platform.machine() == "arm64" else "x64"
        candidates.sort(key=lambda item: not item.parent.name.endswith(arch))
        return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    return None


@pytest.fixture(scope="module")
def chromium() -> Iterator[Browser]:
    api = pytest.importorskip("playwright.sync_api", reason="Playwright browser extra unavailable")
    override = _local_chromium()
    with api.sync_playwright() as driver:
        launch_kwargs = {"headless": True}
        if os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
            launch_kwargs["executable_path"] = str(override)
        try:
            browser = driver.chromium.launch(**launch_kwargs)
        except api.Error as exc:
            if "Executable doesn't exist" not in str(exc) or "executable_path" in launch_kwargs:
                raise
            if override is None:
                pytest.skip(
                    "Chromium unavailable; run `python -m playwright install chromium` or set "
                    "PLAYWRIGHT_CHROMIUM_EXECUTABLE"
                )
            browser = driver.chromium.launch(headless=True, executable_path=str(override))
        try:
            yield browser
        finally:
            browser.close()


@dataclass
class OfflineTrace:
    requests: list[tuple[str, str]] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def assert_clean(self, page: Page) -> None:
        assert page.url.startswith("file://"), page.url
        assert self.requests == [], self.requests
        assert self.denied == [], self.denied
        assert self.errors == [], self.errors
        assert page.evaluate("window.__evalscopeTestNetwork") == []
        external = page.evaluate(
            """performance.getEntriesByType('resource')
              .map(r => r.name).filter(n => /^(https?|wss?):/i.test(n))"""
        )
        assert external == [], external


@contextmanager
def offline_browser(
    browser: Browser,
    *,
    viewport: dict[str, int] | None = None,
    clipboard_fallback: bool = False,
) -> Iterator[tuple[BrowserContext, Page, OfflineTrace]]:
    """Block HTTP(S)/WS, observe attempted traffic, and give the test a real file page."""
    trace = OfflineTrace()
    context = browser.new_context(
        offline=True,
        service_workers="block",
        accept_downloads=True,
        viewport=viewport,
    )
    context.set_default_timeout(8_000)
    context.add_init_script(_TRACE_JS)
    if clipboard_fallback:
        context.add_init_script(_COPY_FALLBACK_JS)

    def deny(route: Any) -> None:
        trace.denied.append(route.request.url)
        route.abort("internetdisconnected")

    context.route(_NETWORK, deny)
    if hasattr(context, "route_web_socket"):

        def deny_socket(route: Any) -> None:
            trace.denied.append(route.url)
            route.close()

        context.route_web_socket(_NETWORK, deny_socket)
    context.on(
        "request",
        lambda req: (
            trace.requests.append((req.method, req.url)) if _NETWORK.match(req.url) else None
        ),
    )
    page = context.new_page()
    page.on("pageerror", lambda error: trace.errors.append(str(error)))
    try:
        yield context, page, trace
    finally:
        context.close()
