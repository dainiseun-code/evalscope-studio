"""Read only the documented split-audit projection; never import its producer."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import ValidationError

from .models import PathInput, UpstreamSummary

_COUNTS = ("confirmed_violation", "potential_risk", "not_run", "passed")


def read_badge(path: PathInput | None) -> UpstreamSummary | None:
    if path is None:
        return None
    try:
        with Path(path).open(encoding="utf-8") as stream:
            source = json.load(stream)
        version = source["schema_version"]
        if not isinstance(version, str) or not re.fullmatch(r"1\.\d+(?:\.\d+)?", version):
            return UpstreamSummary(
                status="unavailable", reason="Unsupported upstream schema version."
            )
        verdict = source["verdict"]
        status = verdict["status"]
        if status not in ("pass", "warn", "fail"):
            raise ValueError("unknown verdict")
        counts = {key: verdict["counts"][key] for key in _COUNTS}
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError("invalid counts")
        tool = source["metadata"]["tool_version"]
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("invalid upstream version")
        return UpstreamSummary(
            schema_version=version, tool_version=tool, status=status, counts=counts
        )
    except OSError:
        return UpstreamSummary(status="unavailable", reason="Upstream report could not be read.")
    except (KeyError, TypeError, ValueError, RecursionError, ValidationError):
        return UpstreamSummary(status="unavailable", reason="Malformed upstream report or verdict.")
