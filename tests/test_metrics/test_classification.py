"""Numerical and public-report checks for E3 binary classification."""

import json
from math import log

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from evalscope import EvalConfig, evaluate
from evalscope.config import Costs
from evalscope.metrics.classification import classify
from evalscope.metrics.thresholds import prepare_scores


def test_six_row_oracle_exact_counts_and_metrics(six_row_oracle: pl.DataFrame) -> None:
    report = evaluate(
        six_row_oracle,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        config=EvalConfig(costs=Costs(fp=1, fn=5)),
    )
    assert report.confusions == {
        "A": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
        "B": {"TP": 2, "FP": 1, "FN": 1, "TN": 2},
    }
    expected = {
        "accuracy": (1 / 2, 2 / 3),
        "precision": (1 / 2, 2 / 3),
        "recall": (1 / 3, 2 / 3),
        "specificity": (2 / 3, 2 / 3),
        "f1": (2 / 5, 2 / 3),
        "alert_rate": (2 / 6, 3 / 6),
        "roc_auc": (6 / 9, 7 / 9),
        "average_precision": (34 / 45, 13 / 15),
        "brier": (1.75 / 6, 1.445 / 6),
        "expected_cost": (11 / 6, 6 / 6),
    }
    for index, name in enumerate(("A", "B")):
        leaderboard = report.leaderboard[name]
        for metric, oracle in expected.items():
            estimate = leaderboard[metric]
            assert estimate.metric_id == metric
            assert estimate.value == pytest.approx(oracle[index], abs=1e-14, rel=0)
        outcomes = six_row_oracle["y"].to_numpy()
        scores = six_row_oracle[name].to_numpy()
        assert leaderboard["roc_auc"].value == pytest.approx(roc_auc_score(outcomes, scores))
        assert leaderboard["average_precision"].value == pytest.approx(
            average_precision_score(outcomes, scores)
        )
        loss = -sum(log(p if y else 1 - p) for y, p in zip(outcomes, scores, strict=True)) / 6
        assert leaderboard["log_loss"].value == pytest.approx(loss, abs=1e-14, rel=0)
        assert leaderboard["expected_cost"].direction == "lower"
        assert report.operating_points[name].costs == Costs(fp=1, fn=5)

    comparison = report.compare("A", "B")
    assert comparison.quadrants == {
        "both_right": 2,
        "only_b_right": 2,
        "only_a_right": 1,
        "both_wrong": 1,
    }
    a_f1 = report.leaderboard["A"]["f1"].value
    b_f1 = report.leaderboard["B"]["f1"].value
    assert a_f1 is not None and b_f1 is not None
    assert b_f1 - a_f1 == pytest.approx(4 / 15)


def test_public_roc_and_pr_coordinates_retain_exact_ties_and_step_ap() -> None:
    y = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    p = np.array([0.0, 0.22, 0.73, 0.73, 1.0, 1.0])
    report = evaluate(pl.DataFrame({"y": y, "p": p}), y_true="y", models={"A": "p"})
    curves = report.curves["A"]
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y, p)
    np.testing.assert_allclose(curves.roc, np.column_stack((fpr, tpr)), rtol=0, atol=1e-14)
    np.testing.assert_allclose(curves.pr, np.column_stack((recall, precision)), rtol=0, atol=1e-14)
    estimates = report.leaderboard["A"]
    assert estimates["roc_auc"].value == pytest.approx(roc_auc_score(y, p), rel=0, abs=1e-14)
    assert estimates["average_precision"].value == pytest.approx(
        average_precision_score(y, p), rel=0, abs=1e-14
    )
    assert estimates["average_precision"].value != pytest.approx(auc(recall, precision))


def test_payoff_and_cost_estimates_reverse_value_and_direction() -> None:
    truth = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    scores = np.array([0.8, 0.5, 0.3, 0.7, 0.4, 0.2])
    active = scores >= 0.5
    prepared = prepare_scores(truth, scores)
    costs = Costs(tp=-2, fp=4, fn=3, tn=-1)
    payoffs = Costs(tp=2, fp=-4, fn=-3, tn=1)
    counts, estimates, _ = classify(
        truth, scores, active, kind="prob", costs=costs, prepared=prepared
    )
    same_counts, payoff_estimates, _ = classify(
        truth, scores, active, kind="prob", costs=payoffs, prepared=prepared, objective="payoff"
    )
    assert counts == same_counts == {"TP": 2, "FP": 1, "FN": 1, "TN": 2}
    assert estimates["expected_cost"].value == pytest.approx(1 / 6)
    assert estimates["expected_cost"].direction == "lower"
    assert payoff_estimates["expected_payoff"].value == pytest.approx(-1 / 6)
    assert payoff_estimates["expected_payoff"].direction == "higher"


@pytest.mark.parametrize(
    ("threshold", "confusion", "precision", "recall", "specificity", "f1", "alert_rate"),
    [
        (0.0, {"TP": 2, "FP": 2, "FN": 0, "TN": 0}, 0.5, 1.0, 0.0, 2 / 3, 1.0),
        (1.0, {"TP": 0, "FP": 0, "FN": 2, "TN": 2}, None, 0.0, 1.0, 0.0, 0.0),
    ],
)
def test_all_positive_and_all_negative_decisions(
    threshold: float,
    confusion: dict[str, int],
    precision: float | None,
    recall: float,
    specificity: float,
    f1: float,
    alert_rate: float,
) -> None:
    data = pl.DataFrame({"y": [1, 0, 1, 0], "p": [0.0, 0.75, 0.5, 0.25]})
    report = evaluate(data, y_true="y", models={"A": "p"}, config=EvalConfig(threshold=threshold))
    assert report.confusions["A"] == confusion
    metrics = report.leaderboard["A"]
    assert metrics["accuracy"].value == 0.5
    assert metrics["precision"].value == precision
    if precision is None:
        assert metrics["precision"].reason
        assert metrics["precision"].denominator == 0
    assert metrics["recall"].value == recall
    assert metrics["specificity"].value == specificity
    assert metrics["f1"].value == pytest.approx(f1)
    assert metrics["alert_rate"].value == alert_rate


def test_probability_endpoints_are_valid_and_only_log_loss_is_clipped() -> None:
    data = pl.DataFrame({"y": [1, 0, 1, 0], "p": [0.0, 1.0, 1.0, 0.0]})
    report = evaluate(data, y_true="y", models={"A": "p:prob"}, config=EvalConfig(threshold=1.0))
    assert report.confusions["A"] == {"TP": 1, "FP": 1, "FN": 1, "TN": 1}
    metrics = report.leaderboard["A"]
    assert metrics["brier"].value == 0.5
    assert metrics["roc_auc"].value == 0.5
    assert metrics["average_precision"].value == 0.5
    assert metrics["log_loss"].value == pytest.approx(
        -(log(1e-15) + log(1.0 - (1.0 - 1e-15)) + 2 * log(1.0 - 1e-15)) / 4,
        abs=1e-12,
        rel=0,
    )


def test_single_class_retains_valid_loss_and_only_undefined_rates_are_null() -> None:
    data = pl.DataFrame({"y": [0, 0, 0], "p": [0.1, 0.25, 0.3]})
    report = evaluate(data, y_true="y", models={"A": "p"})
    metrics = report.leaderboard["A"]
    assert report.confusions["A"] == {"TP": 0, "FP": 0, "FN": 0, "TN": 3}
    for metric in ("precision", "recall", "f1", "roc_auc", "average_precision"):
        assert metrics[metric].value is None
        assert metrics[metric].reason
    assert metrics["accuracy"].value == metrics["specificity"].value == 1
    assert metrics["alert_rate"].value == 0
    assert metrics["brier"].value == pytest.approx((0.01 + 0.0625 + 0.09) / 3)
    assert metrics["log_loss"].value == pytest.approx(-log(0.9 * 0.75 * 0.7) / 3)
    assert not report.curves["A"].roc and not report.curves["A"].pr
    assert report.curves["A"].reason


def test_hard_model_matches_decision_metrics_but_not_probability_metrics(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns((pl.col("A") >= 0.5).alias("hard"))
    report = evaluate(frame, y_true="y", models={"A": "A", "hard": "hard"}, id_col="id")
    prob, hard = report.leaderboard["A"], report.leaderboard["hard"]
    assert report.confusions["A"] == report.confusions["hard"]
    for name in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "alert_rate",
        "expected_cost",
    ):
        assert hard[name] == prob[name]
    for name in ("roc_auc", "average_precision", "brier", "log_loss", "ece"):
        assert prob[name].value is not None
        assert hard[name].value is None
        reason = hard[name].reason or ""
        assert "hard" in reason.lower() and "probab" in reason.lower()
        assert json.loads(hard[name].model_dump_json())["value"] is None
    assert report.operating_points["hard"].threshold is None
    assert not report.sweeps.get("hard")
    curves = report.curves["hard"]
    assert not curves.roc and not curves.pr and curves.reason


def test_same_numeric_threshold_does_not_copy_masks_or_override_hard_labels(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns((pl.col("A") >= 0.5).alias("hard"))
    report = evaluate(
        frame,
        y_true="y",
        models={"A": "A", "B": "B", "hard": "hard"},
        config=EvalConfig(threshold=0.8),
    )
    assert report.operating_points["A"].threshold == report.operating_points["B"].threshold == 0.8
    assert report.confusions == {
        "A": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
        "B": {"TP": 1, "FP": 0, "FN": 2, "TN": 3},
        "hard": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
    }
    assert report.operating_points["hard"].threshold is None


def test_fixed_grid_sweep_matches_independent_masks_at_every_threshold() -> None:
    y = np.array([0, 1, 0, 1, 1, 0], dtype=bool)
    p = np.array([0.0, 0.25, 0.25, 0.50, 0.57, 1.0])
    report = evaluate(pl.DataFrame({"y": y, "p": p}), y_true="y", models={"A": "p"})
    sweep = report.sweeps["A"]
    assert len(sweep) == 101
    for index, point in enumerate(sweep):
        threshold = index / 100
        assert point.threshold == threshold
        mask = p >= threshold
        assert (point.TP, point.FP, point.FN, point.TN) == (
            np.count_nonzero(mask & y),
            np.count_nonzero(mask & ~y),
            np.count_nonzero(~mask & y),
            np.count_nonzero(~mask & ~y),
        )
