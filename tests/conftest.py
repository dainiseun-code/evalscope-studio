import polars as pl
import pytest


@pytest.fixture
def six_row_oracle() -> pl.DataFrame:
    """The worked six-row table shared by the milestone plans."""
    return pl.DataFrame(
        {
            "id": ["r1", "r2", "r3", "r4", "r5", "r6"],
            "y": [1, 1, 1, 0, 0, 0],
            "A": [0.90, 0.40, 0.20, 0.80, 0.30, 0.10],
            "B": [0.85, 0.70, 0.10, 0.40, 0.60, 0.05],
        }
    )
