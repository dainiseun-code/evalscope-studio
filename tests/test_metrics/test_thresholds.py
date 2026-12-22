"""Independent exact-candidate and capacity oracles for threshold solvers."""

import json
from itertools import product

import numpy as np
import pytest

from evalscope.config import Costs
from evalscope.metrics.thresholds import decision_mask, prepare_scores, solve


def test_solvers_use_exact_score_boundaries_not_snapshot_grid() -> None:
    truth = np.array([1, 0, 1, 0], dtype=bool)
    scores = np.array([0.853, 0.852, 0.851, 0.401])
    ordinals = np.arange(len(truth))
    prepared = prepare_scores(truth, scores)

    cases = [
        ("max_f1", {}, 0.851, 4 / 5, 3),
        ("youden", {}, 0.853, 1 / 2, 1),
        ("precision_floor", {"floor": 0.75}, 0.853, 1 / 2, 1),
        ("recall_floor", {"floor": 0.75}, 0.851, 2 / 3, 3),
        ("min_cost", {"costs": Costs(fp=1, fn=5)}, 0.851, 1 / 4, 3),
    ]
    for method, options, threshold, achieved, alerts in cases:
        result = solve("A", prepared, method, **options)
        assert result.reason is None
        assert result.point is not None
        assert result.point.threshold == threshold
        assert result.point.decision_rule == ">="
        assert result.achieved == pytest.approx(achieved, abs=1e-14, rel=0)
        assert result.alert_count == alerts
        np.testing.assert_array_equal(
            decision_mask(scores, ordinals, result.point), scores >= threshold
        )


def test_max_f1_ties_prefer_fewer_alerts() -> None:
    truth = np.array([1, 0, 0, 1], dtype=bool)
    scores = np.array([0.95, 0.8, 0.5, 0.2])
    result = solve("A", prepare_scores(truth, scores), "max_f1")
    assert result.point is not None
    assert result.point.threshold == 0.95
    assert result.alert_count == 1
    assert result.achieved == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("method", "truth", "floor"),
    [
        ("precision_floor", [0, 1], 0.75),
        ("recall_floor", [0, 0], 0.5),
        ("youden", [1, 1], 0.5),
        ("max_f1", [0, 0], 0.5),
    ],
)
def test_undefined_or_infeasible_objectives_do_not_fall_back_to_default(
    method: str,
    truth: list[int],
    floor: float,
) -> None:
    scores = np.array([0.9, 0.4])
    prepared = prepare_scores(np.array(truth, dtype=bool), scores)
    result = solve("A", prepared, method, floor=floor)
    if method == "max_f1":
        # An alerted false positive gives denominator > 0 and F1 = 0, even though
        # the all-negative decision has undefined F1.
        assert result.point is not None and result.point.threshold == 0.9
        assert result.achieved == 0.0 and result.alert_count == 1
    else:
        assert result.point is None
        assert result.achieved is None
        assert result.reason


def test_all_tied_probabilities_keep_threshold_candidates_atomic_and_finite() -> None:
    truth = np.array([1, 0, 0, 1], dtype=bool)
    scores = np.ones(len(truth))
    ordinals = np.arange(len(truth))
    prepared = prepare_scores(truth, scores)
    all_alerted = solve("A", prepared, "max_f1")
    assert all_alerted.point is not None
    assert all_alerted.point.threshold == 1.0
    assert all_alerted.alert_count == 4
    np.testing.assert_array_equal(decision_mask(scores, ordinals, all_alerted.point), [True] * 4)

    none_alerted = solve("A", prepared, "min_cost")
    assert none_alerted.point is not None
    assert none_alerted.alert_count == 0
    assert none_alerted.achieved == 0.5
    np.testing.assert_array_equal(decision_mask(scores, ordinals, none_alerted.point), [False] * 4)
    payload = json.loads(none_alerted.point.model_dump_json())
    assert payload != json.loads(all_alerted.point.model_dump_json())
    assert payload["threshold"] is None
    restored = type(none_alerted.point).model_validate_json(none_alerted.point.model_dump_json())
    np.testing.assert_array_equal(decision_mask(scores, ordinals, restored), [False] * 4)


def test_max_payoff_reverses_sign_and_uses_all_confusion_cell_values() -> None:
    truth = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    scores = np.array([0.95, 0.85, 0.7, 0.6, 0.3, 0.1])
    prepared = prepare_scores(truth, scores)
    costs = Costs(tp=-2, fp=4, fn=3, tn=-1)
    payoffs = Costs(tp=2, fp=-4, fn=-3, tn=1)
    minimum = solve("A", prepared, "min_cost", costs=costs)
    maximum = solve("A", prepared, "max_payoff", costs=payoffs)
    assert minimum.point is not None and maximum.point is not None
    assert minimum.point.threshold == maximum.point.threshold == 0.7
    # TP=2, FP=1, FN=1, TN=2; total cost -4 + 4 + 3 - 2 = 1.
    assert minimum.achieved == pytest.approx(1 / 6)
    assert maximum.achieved == pytest.approx(-1 / 6)
    assert minimum.alert_count == maximum.alert_count == 3
    assert minimum.point.costs == costs
    assert maximum.point.costs == payoffs


@pytest.mark.parametrize(
    ("percent", "expected"),
    [
        (0, [False, False, False, False]),
        (49.9, [True, False, False, False]),
        (50, [True, True, False, False]),
        (100, [True, True, True, True]),
    ],
)
def test_top_k_floors_capacity_and_breaks_ties_in_original_row_order(
    percent: float,
    expected: list[bool],
) -> None:
    truth = np.array([0, 1, 0, 1], dtype=bool)
    scores = np.array([0.9, 0.7, 0.7, 0.1])
    ordinals = np.arange(len(truth))
    point = solve(
        "A",
        prepare_scores(truth, scores, ordinals),
        "top_k",
        capacity_percent=percent,
    )
    assert point.point is not None
    assert point.point.method == "capacity"
    assert point.point.threshold is None
    assert point.point.capacity_rows == point.alert_count == sum(expected)
    assert point.achieved == sum(expected) / 4
    if point.alert_count:
        last = point.alert_count - 1
        assert point.point.cutoff == scores[last]
        assert point.point.tie_ordinal == ordinals[last]
    else:
        assert point.point.cutoff is None and point.point.tie_ordinal is None
    restored = type(point.point).model_validate_json(point.point.model_dump_json())
    np.testing.assert_array_equal(decision_mask(scores, ordinals, restored), expected)


def test_top_k_boundary_uses_supplied_ordinals_even_after_row_reordering() -> None:
    truth = np.array([0, 1, 1, 0], dtype=bool)
    scores = np.array([0.7, 0.1, 0.9, 0.7])
    ordinals = np.array([90, 76, 40, 2])
    point = solve("A", prepare_scores(truth, scores, ordinals), "top_k", capacity_percent=50)
    assert point.point is not None
    chosen = decision_mask(scores, ordinals, point.point)
    np.testing.assert_array_equal(chosen, [False, False, True, True])
    permutation = np.array([3, 1, 0, 2])
    relocated = decision_mask(scores[permutation], ordinals[permutation], point.point)
    np.testing.assert_array_equal(relocated, chosen[permutation])


@pytest.mark.parametrize("capacity", [-0.01, 100.01, float("inf"), float("nan")])
def test_top_k_rejects_invalid_capacity_instead_of_clamping(capacity: float) -> None:
    prepared = prepare_scores(np.array([True]), np.array([0.5]))
    with pytest.raises(ValueError):
        solve("A", prepared, "top_k", capacity_percent=capacity)


def test_exact_max_f1_against_exhaustive_threshold_masks_with_ties() -> None:
    scores = np.array([1.0, 0.673, 0.673, 0.0])
    ordinals = np.arange(len(scores))
    for labels in product((False, True), repeat=len(scores)):
        y = np.asarray(labels)
        candidates = []
        for threshold in np.unique(scores):
            mask = scores >= threshold
            alerts = np.count_nonzero(mask)
            denom = alerts + np.count_nonzero(y)
            if denom:
                f1 = 2 * np.count_nonzero(mask & y) / denom
                candidates.append((f1, -alerts, threshold))
        if y.any():
            candidates.append((0.0, 0, np.inf))
        value, neg_alerts, _ = max(candidates)
        result = solve("A", prepare_scores(y, scores), "max_f1")
        assert result.point is not None
        assert result.achieved == pytest.approx(value)
        assert result.alert_count == -neg_alerts
        assert np.count_nonzero(decision_mask(scores, ordinals, result.point)) == -neg_alerts
