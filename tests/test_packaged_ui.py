"""Smoke the installed UI entry points rather than a Vite development server."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import polars as pl

from evalscope import evaluate, launch


def test_installed_assets() -> None:
    static = files("evalscope").joinpath("static")
    manifest = json.loads(static.joinpath("live", ".vite", "manifest.json").read_text())
    for entry in manifest.values():
        assert static.joinpath("live", entry["file"]).is_file()
    assert 'id="evalscope-snapshot"' in static.joinpath("snapshot.html").read_text()


def test_script_safe_snapshot(tmp_path: Path) -> None:
    frame = pl.DataFrame({"truth": [0, 1, 0, 1], "p": [0.1, 0.85, 0.3, 0.6]})
    report = evaluate(frame, y_true="truth", models={"</script><b>literal</b>": "p"})
    path = tmp_path / "safe.html"
    report.to_html(path)
    html = path.read_text()
    assert "</script><b>literal</b>" not in html
    payload = re.search(r'<script(?=[^>]*id="evalscope-snapshot")[^>]*>(.*?)</script>', html, re.S)
    assert payload
    assert "</script><b>literal</b>" in json.loads(payload[1])["report"]["confusions"]


def test_launch_serves_bound_listener() -> None:
    with launch(no_open=True, port=0) as server:
        with urlopen(server.url, timeout=5) as response:
            assert response.status == 200
            assert "html" in response.headers["Content-Type"]
        with urlopen(f"{server.url}/api/state", timeout=5) as response:
            assert json.load(response)["dataset_version"] is None
