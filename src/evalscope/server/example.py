"""Small public wire example; full synthetic story presets share this load path."""

from typing import Any

import polars as pl


def preset_inputs(name: str) -> tuple[pl.DataFrame, dict[str, Any]]:
    if name != "six-row":
        raise ValueError(f"Unknown demo preset: {name!r}")
    return pl.DataFrame(
        {
            "id": ["r1", "r2", "r3", "r4", "r5", "r6"],
            "y": [1, 1, 1, 0, 0, 0],
            "A": [0.9, 0.4, 0.2, 0.8, 0.3, 0.1],
            "B": [0.85, 0.7, 0.1, 0.4, 0.6, 0.05],
        }
    ), {"y_true": "y", "id_col": "id", "models": {"A": "A", "B": "B"}}
