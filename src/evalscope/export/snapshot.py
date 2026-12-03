"""Atomic artifact writes and the packaged single-file template."""

from __future__ import annotations

import os
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import EvaluationReport


def write_atomic(path: str | Path, content: str) -> None:
    target = Path(path)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".evalscope-", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def render_html(report: EvaluationReport) -> str:
    from ..models import EvalSnapshot

    resource = files("evalscope").joinpath("static", "snapshot.html")
    template = resource.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="evalscope-snapshot">{}</script>'
    if template.count(marker) != 1:
        raise RuntimeError("Snapshot build is missing its single JSON slot")
    payload = (
        EvalSnapshot(
            schema_version=report.schema_version,
            report=report,
            state=report.captured_state,
            markdown=report.to_markdown(),
        )
        .model_dump_json()
        .replace("<", "\\u003c")
    )
    return template.replace(marker, marker.replace("{}", payload))


def write_html(report: EvaluationReport, path: str | Path) -> None:
    write_atomic(path, render_html(report))
