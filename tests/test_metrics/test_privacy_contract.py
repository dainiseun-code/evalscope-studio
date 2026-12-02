import json

import polars as pl
import pytest
from pydantic import ValidationError

from evalscope import EvalConfig, EvaluationReport, evaluate


def test_redacted_report_reader_rejects_hidden_scatter(six_row_oracle: pl.DataFrame) -> None:
    report = evaluate(
        six_row_oracle, y_true="y", models={"A": "A", "B": "B"}, config=EvalConfig(no_samples=True)
    )
    payload = report.model_dump(mode="json")
    payload["comparisons"][0]["scatter"] = [[0.123456789, 0.987654321, 1]]
    with pytest.raises(ValidationError, match="redacted"):
        EvaluationReport.model_validate_json(json.dumps(payload))
