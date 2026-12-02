import pytest

from evalscope.config import Costs
from evalscope.metrics.thresholds import prepare_scores, solve, sweep


@pytest.mark.parametrize(("method", "sign"), [("min_cost", 1), ("max_payoff", -1)])
def test_decision_independent_decimal_matrix_favors_no_alerts(method: str, sign: int) -> None:
    prepared = prepare_scores([0, 0, 0, 1], [1, 2 / 3, 1 / 3, 0])
    costs = Costs(tp=sign * 0.3, fn=sign * 0.3, fp=sign * 0.1, tn=sign * 0.1)
    result = solve("m", prepared, method, costs=costs)
    assert result.point is not None and result.point.method == "all_negative"
    assert result.alert_count == 0
    assert result.achieved == sign * 0.15


def test_optimum_with_cost_contrasts_too_wide_for_int64() -> None:
    # Maximize the tiny positive reward before incurring the enormous false-positive cost.
    prepared = prepare_scores([1, 0, 1], [0.9, 0.6, 0.3])
    result = solve("m", prepared, "max_payoff", costs=Costs(tp=3e-200, fn=0, fp=-1e308))
    assert result.alert_count == 1
    assert result.achieved == 1e-200


def test_sweep_rates_and_extreme_but_finite_mean() -> None:
    rows = sweep(
        prepare_scores([1, 1, 0], [0.9, 0.3, 0.6]),
        costs=Costs(tp=1e308, fp=1e308, fn=1e308, tn=1e308),
    )
    assert all(row.mean_value == 1e308 for row in rows)
    assert (rows[50].precision, rows[50].recall, rows[50].f1) == (0.5, 0.5, 0.5)
    assert (rows[-1].precision, rows[-1].recall, rows[-1].f1) == (None, 0, 0)
    absent = sweep(prepare_scores([0], [0.1]))[-1]
    assert (absent.precision, absent.recall, absent.f1) == (None, None, None)
