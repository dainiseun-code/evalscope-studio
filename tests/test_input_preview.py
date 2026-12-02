import json
from pathlib import Path

import polars as pl

from evalscope.inspection import inspect_dataset
from evalscope.upstream import read_badge


def test_preview_preserves_csv_identifiers_and_bounds_work(tmp_path: Path) -> None:
    path = tmp_path / "preview.csv"
    path.write_text("id,y,p,date\n" + "".join(f"{i:04},0,.3,2026-01-01\n" for i in range(130)))
    info = inspect_dataset(path)
    assert info.preview[0]["id"] == "0000"
    assert len(info.preview) == info.sample_rows == 100
    assert {hint.role for hint in info.suggestions} == {"id", "truth", "time", "prediction"}
    assert info.display_name == "preview.csv"
    assert "Rare" in info.warnings[0]
    assert inspect_dataset(pl.DataFrame({"absent": [None]})).suggestions == ()


def test_badge_is_a_projection_not_an_upstream_archive(tmp_path: Path) -> None:
    counts = {"confirmed_violation": 1, "potential_risk": 0, "passed": 4, "not_run": 0}
    path = tmp_path / "audit.json"
    source = {
        "schema_version": "1.2",
        "metadata": {"tool_version": "1.2.1", "source": "/private/path/to/training-data"},
        "verdict": {"status": "fail", "counts": counts},
        "offending_records": ["DO_NOT_COPY_ME"],
    }
    path.write_text(json.dumps(source))
    badge = read_badge(path)
    assert badge and badge.status == "fail"
    assert (
        "DO_NOT_COPY_ME" not in badge.model_dump_json()
        and "/private/path" not in badge.model_dump_json()
    )
    counts["passed"] = -1
    path.write_text(json.dumps(source))
    bad = read_badge(path)
    assert bad and bad.status == "unavailable" and bad.reason
