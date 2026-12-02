import polars as pl
import pytest
from pydantic import ValidationError

from evalscope import evaluate
from evalscope.config import Costs
from evalscope.loader import load_dataset
from evalscope.metrics.thresholds import prepare_scores, solve
from evalscope.models import OperatingPoint


def test_capacity_applies_before_time_filter() -> None:
    frame = pl.DataFrame(
        {
            "y": [1, 0, 1, 0],
            "p": [0.9, 0.7, 0.7, 0.1],
            "date": ["2025-01-01", "invalid", "2025-01-02", "2025-01-02"],
        }
    )
    ds = load_dataset(frame, y_true="y", models={"A": "p"}, time_col="date")
    point = solve("A", prepare_scores(ds.y, ds.scores["A"]), "top_k", capacity_percent=50).point
    assert point is not None
    report = evaluate(
        frame, y_true="y", models={"A": "p"}, time_col="date", operating_points={"A": point}
    )
    assert report.confusions["A"] == {"TP": 1, "FP": 1, "FN": 1, "TN": 1}
    assert report.trends["A"].invalid_times == 1
    assert report.trends["A"].periods[-1].f1 == 0


def test_payoff_is_not_labeled_as_a_cost() -> None:
    frame = pl.DataFrame({"y": [1, 0, 0, 1], "p": [0.8, 0.7, 0.3, 0.6]})
    ds = load_dataset(frame, y_true="y", models={"A": "p"})
    solved = solve(
        "A",
        prepare_scores(ds.y, ds.scores["A"]),
        "max_payoff",
        costs=Costs(tp=2, tn=0, fp=-1, fn=-2),
    )
    assert solved.point is not None
    result = evaluate(frame, y_true="y", models={"A": "p"}, operating_points={"A": solved.point})
    payoff = result.leaderboard["A"]["expected_payoff"]
    assert payoff.value == solved.achieved and payoff.direction == "higher"


def test_capacity_is_not_executable_without_a_boundary() -> None:
    with pytest.raises(ValidationError):
        OperatingPoint(
            model="A",
            method="capacity",
            decision_rule="top_k",
            capacity_rows=4,
            tie_rule="base_order",
        )
