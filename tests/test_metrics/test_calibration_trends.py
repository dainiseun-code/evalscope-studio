"""Calibration identities and UTC period aggregation for E3."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from evalscope import EvalConfig, evaluate
from evalscope.metrics.calibration import calibration, signed_bias
from evalscope.metrics.trends import trends


def test_two_bin_oracle_distinguishes_binned_from_raw_murphy_brier(
    six_row_oracle: pl.DataFrame,
) -> None:
    y = six_row_oracle["y"].to_numpy()
    p = six_row_oracle["A"].to_numpy()
    result = calibration(y, p, strategy="uniform", bins=2)

    assert [(b.left, b.right, b.count) for b in result.bins] == [(0.0, 0.5, 4), (0.5, 1.0, 2)]
    assert [b.mean_score for b in result.bins] == pytest.approx([0.25, 0.85])
    assert [b.observed_rate for b in result.bins] == [0.5, 0.5]
    assert result.ece == pytest.approx(17 / 60, abs=1e-14, rel=0)
    assert result.mce == pytest.approx(0.35, abs=1e-14, rel=0)
    binned = result.binned
    exact = result.exact
    assert binned is not None and exact is not None
    assert (
        binned.reliability,
        binned.resolution,
        binned.uncertainty,
        binned.brier,
    ) == pytest.approx(
        (0.0825, 0.0, 0.25, 0.3325),
        abs=1e-14,
        rel=0,
    )
    assert (exact.reliability, exact.resolution, exact.uncertainty, exact.brier) == pytest.approx(
        (1.75 / 6, 0.25, 0.25, 1.75 / 6),
        abs=1e-14,
        rel=0,
    )
    assert binned.brier != pytest.approx(exact.brier)

    report = evaluate(
        six_row_oracle,
        y_true="y",
        models={"A": "A"},
        config=EvalConfig(calibration_bins=2),
    )
    assert report.calibration["A"]["uniform"].bins == result.bins
    assert report.leaderboard["A"]["ece"].value == pytest.approx(17 / 60)
    assert set(report.calibration["A"]) == {"uniform", "quantile"}


def test_default_uniform_bins_have_exact_endpoint_policy_and_empty_bin_nulls() -> None:
    result = calibration(
        np.array([0, 1, 0, 1, 1]),
        np.array([0.0, 0.1, 0.3, 0.9, 1.0]),
    )
    assert len(result.bins) == 10
    assert [(row.left, row.right) for row in result.bins] == [
        (i / 10, (i + 1) / 10) for i in range(10)
    ]
    assert [row.count for row in result.bins] == [1, 1, 0, 1, 0, 0, 0, 0, 0, 2]
    assert result.bins[-1].mean_score == pytest.approx(0.95)
    assert result.bins[-1].observed_rate == 1.0
    for row in result.bins:
        if not row.count:
            assert row.mean_score is None and row.observed_rate is None
    histogram = result.histogram
    assert histogram is not None
    assert histogram.edges == tuple(i / 10 for i in range(11))
    assert histogram.positive == (0, 1, 0, 0, 0, 0, 0, 0, 0, 2)
    assert histogram.negative == (1, 0, 0, 1, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("p", "expected_edges", "mean"),
    [([0.0, 0.0, 0.0, 1.0, 1.0], (0.0, 1.0), 0.4), ([0.42] * 5, (0.42, 0.42), 0.42)],
)
def test_quantile_bins_collapse_ties_and_handle_constant_forecast(
    p: list[float],
    expected_edges: tuple[float, float],
    mean: float,
) -> None:
    result = calibration(np.array([0, 1, 0, 1, 0]), np.asarray(p), strategy="quantile", bins=4)
    assert len(result.bins) == 1
    row = result.bins[0]
    assert (row.left, row.right) == expected_edges
    assert row.count == 5
    assert row.mean_score == pytest.approx(mean)
    assert row.observed_rate == 0.4
    assert result.ece == pytest.approx(abs(mean - 0.4))
    assert result.mce == pytest.approx(abs(mean - 0.4))


def test_exact_murphy_reconciles_duplicate_forecasts_with_mixed_outcomes() -> None:
    y = np.array([0, 1, 0, 0, 1, 1])
    p = np.array([0.2, 0.2, 0.6, 0.6, 0.9, 0.9])
    result = calibration(y, p, bins=2)
    exact = result.exact
    assert exact is not None
    assert exact.reliability == pytest.approx((0.3**2 + 0.6**2 + 0.1**2) / 3)
    assert exact.resolution == pytest.approx(1 / 6)
    assert exact.uncertainty == 0.25
    assert exact.reliability - exact.resolution + exact.uncertainty == pytest.approx(
        np.mean((p - y) ** 2),
        abs=1e-14,
        rel=0,
    )
    assert exact.brier == pytest.approx(np.mean((p - y) ** 2), abs=1e-14, rel=0)


def test_hard_label_calibration_is_unavailable() -> None:
    result = calibration(np.array([0, 1]), np.array([0, 1]), kind="hard")
    assert result.ece is None and result.mce is None
    assert not result.bins
    assert result.exact is None and result.binned is None
    assert result.histogram is None
    assert result.reason and "probab" in result.reason.lower()


def test_verification_calibration_bias_is_signed_and_uses_only_members() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.7, 0.6, 0.4, 0.3])
    assert signed_bias(y, p, [True, True, False, False]) == pytest.approx(0.65)
    assert signed_bias(y, p, [False, False, True, True]) == pytest.approx(-0.65)
    assert signed_bias(y, p, [False] * 4) is None


@pytest.mark.parametrize(
    ("y", "p", "options"),
    [
        ([0, 1], [0.1], {}),
        ([0, 2], [0.1, 0.9], {}),
        ([0, 1], [0.1, float("nan")], {}),
        ([0, 1], [0.1, 1.01], {}),
        ([0, 1], [0.1, 0.9], {"bins": 0}),
        ([0, 1], [0.1, 0.9], {"strategy": "unknown"}),
    ],
)
def test_calibration_rejects_invalid_values_and_options(
    y: list[int], p: list[float], options: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        calibration(y, p, **options)


def test_trends_reconcile_utc_boundaries_one_class_periods_and_active_mask() -> None:
    frame = pl.DataFrame(
        {
            "y": [1, 0, 1, 1, 0],
            "p": [0.550, 0.9, 0.71, 0.9, 0.39],
            "t": [
                "2025-01-01T23:30:00-02:00",
                "2025-01-02T09:00:00Z",
                "2025-01-03T02:00:00+01:00",
                None,
                "invalid",
            ],
        },
    )
    report = evaluate(
        frame,
        y_true="y",
        models={"A": "p"},
        time_col="t",
        config=EvalConfig(threshold=0.7),
    )
    result = report.trends["A"]
    assert result.invalid_times == 2
    assert result.reason is None
    jan2, jan3 = result.periods
    assert jan2.count == 2 and jan3.count == 1
    assert datetime.fromisoformat(jan2.start) == datetime(2025, 1, 2, tzinfo=UTC)
    assert datetime.fromisoformat(jan3.start) == datetime(2025, 1, 3, tzinfo=UTC)
    assert report.confusions["A"] == {"TP": 2, "FP": 1, "FN": 1, "TN": 1}
    # The .55 positive must not become a TP under the threshold used for trends.
    assert jan2.f1 == 0.0 and jan3.f1 == 1.0
    assert jan2.prevalence == 0.5 and jan3.prevalence == 1.0
    assert jan2.mean_score == pytest.approx(0.725)
    assert jan3.mean_score == pytest.approx(0.71)
    assert jan2.roc_auc == 0.0 and jan2.average_precision == 0.5
    assert jan3.roc_auc is None and jan3.average_precision is None


def test_missing_time_mapping_has_explanatory_empty_state() -> None:
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    result = trends(y, p, p >= 0.5, None)
    assert not result.periods
    assert result.reason and "time" in result.reason.lower()
    invalid = trends(y, p, p >= 0.5, pl.Series([None, None], dtype=pl.Datetime("us", "UTC")))
    assert not invalid.periods
    assert invalid.invalid_times == 2
    assert invalid.reason and invalid.reason != result.reason


def test_hard_label_trend_keeps_decision_metrics_only() -> None:
    y = np.array([0, 1, 1], dtype=bool)
    decisions = np.array([1, 1, 0], dtype=bool)
    times = pl.Series([datetime(2025, 1, 6, tzinfo=UTC)] * 3)
    result = trends(y, decisions, decisions, times, kind="hard")
    (row,) = result.periods
    assert row.count == 3
    assert row.prevalence == pytest.approx(2 / 3)
    assert row.f1 == 0.5
    assert row.mean_score is None and row.roc_auc is None and row.average_precision is None


@pytest.mark.parametrize(
    ("span_days", "explicit", "expected"),
    [
        (60, "auto", "day"),
        (61, "auto", "week"),
        (365, "auto", "week"),
        (366, "auto", "month"),
        (7, "month", "month"),
    ],
)
def test_trend_granularity_auto_boundaries_and_explicit_override(
    span_days: int,
    explicit: str,
    expected: str,
) -> None:
    first = datetime(2025, 1, 6, tzinfo=UTC)
    times = pl.Series([first, first + timedelta(days=span_days)])
    y = np.array([0, 1], dtype=bool)
    p = np.array([0.2, 0.8])
    result = trends(y, p, p >= 0.5, times, period=explicit)
    assert result.period == expected
    assert sum(period.count for period in result.periods) == 2
    assert all(period.count > 0 for period in result.periods)

    def bucket(when: datetime) -> datetime:
        if expected == "month":
            return when.replace(day=1)
        if expected == "week":
            return when - timedelta(days=when.weekday())
        return when

    assert [datetime.fromisoformat(row.start) for row in result.periods] == sorted(
        {bucket(first), bucket(first + timedelta(days=span_days))}
    )
