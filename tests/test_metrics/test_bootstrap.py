"""Independent finite-draw and weighted-resampling oracles for E4."""

from decimal import Decimal
from math import ceil

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from evalscope import EvalConfig, evaluate
from evalscope.config import Costs
from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.bootstrap import (
    bootstrap_metrics,
    draw_weights,
    order_bounds,
    paired_p,
    summarize,
)
from evalscope.metrics.thresholds import prepare_scores, solve
from evalscope.models import MetricEstimate


@pytest.mark.parametrize(("negative", "sign"), [(12, -1), (11, 1)])
def test_exact_order_statistic_inversion_at_500_valid_draws(negative: int, sign: int) -> None:
    draws = np.r_[np.full(negative, -2.0), np.full(500 - negative, 3.0)]
    lower, upper = order_bounds(draws)
    assert lower == (-2.0 if sign < 0 else 3.0)
    assert upper == 3.0
    assert paired_p(draws) == pytest.approx(2 * (negative + 1) / 501)
    assert (lower > 0) == (paired_p(draws) < 0.05)
    assert order_bounds(-draws) == (-upper, -lower)
    assert paired_p(-draws) == paired_p(draws)


@pytest.mark.parametrize("valid", [50, 79, 99, 119, 499, 500, 519, 1000])
def test_exact_alpha_rank_and_zero_ties_preserve_inversion(valid: int) -> None:
    k = ceil(Decimal("0.025") * (valid + 1)) - 1
    for nonpositive in {max(0, k - 1), k, k + 1}:
        for zero in {0, nonpositive}:
            draws = np.r_[
                np.full(nonpositive - zero, -4.0),
                np.zeros(zero),
                np.linspace(1.0, 5.0, valid - nonpositive),
            ]
            # An exact integer alpha rank occurs for e.g. B=519: 2*(12+1)/520=.05.
            # Strict significance means the lower rank stays at 12, not 13.
            for signed in (draws, -draws):
                ordered = sorted(signed)
                lo, hi = order_bounds(signed[::-1], level=0.95)
                assert (lo, hi) == (ordered[k - 1], ordered[valid - k])
                p = paired_p(signed)
                assert p == min(
                    1.0,
                    2
                    * (1 + min(np.count_nonzero(signed <= 0), np.count_nonzero(signed >= 0)))
                    / (valid + 1),
                )
                assert (lo > 0 or hi < 0) == (p < 0.05)
    zeros = np.zeros(valid)
    assert order_bounds(zeros) == (0.0, 0.0)
    assert paired_p(zeros) == 1.0


@pytest.mark.parametrize(("rounds", "minimum"), [(60, 50), (100, 80)])
def test_interval_support_gate_counts_only_finite_draws(rounds: int, minimum: int) -> None:
    estimate = MetricEstimate(
        metric_id="brier",
        value=0.2,
        unit="unitless",
        direction="lower",
        support=15,
    )
    for valid in (minimum - 1, minimum):
        draws = np.r_[np.full(valid, 0.2), np.full(rounds - valid, np.nan)]
        result = summarize(
            estimate,
            draws,
            level=0.95,
            rounds=rounds,
            seed=19,
            method="cluster",
            paired=True,
        )
        assert result.valid_draws == valid and result.requested_draws == rounds
        assert result.seed == 19
        if valid == minimum:
            assert result.interval is not None
            assert result.interval.valid_draws == valid
            assert (result.interval.lower, result.interval.upper) == (0.2, 0.2)
            assert result.p_value == pytest.approx(2 / (1 + valid))
        else:
            assert result.interval is None and result.p_value is None
            assert result.uncertainty_reason == "insufficient_valid_draws"


def _weights(y: np.ndarray, groups: np.ndarray | None, *, rounds: int, seed: int) -> np.ndarray:
    """Collect the aligned per-draw multiplicities only for tiny test fixtures."""
    return np.stack(list(draw_weights(y, groups, rounds, seed)))


def test_row_draws_preserve_observed_strata_and_seed() -> None:
    y = np.array([0, 0, 1, 0, 1], dtype=bool)
    first = _weights(y, None, rounds=503, seed=394)
    assert first.shape == (503, 5)
    assert np.issubdtype(first.dtype, np.integer)
    assert np.all(first >= 0)
    np.testing.assert_array_equal(first[:, y].sum(axis=1), 2)
    np.testing.assert_array_equal(first[:, ~y].sum(axis=1), 3)
    np.testing.assert_array_equal(first, _weights(y, None, rounds=503, seed=394))
    assert not np.array_equal(first, _weights(y, None, rounds=503, seed=395))


def test_repeated_group_carries_all_members_and_realized_denominator() -> None:
    groups = np.array([0, 0, 0, 1, 1, 2])
    y = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
    w = _weights(y, groups, rounds=120, seed=707)
    assert w.shape == (120, 6)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_array_equal(w[:, 1], w[:, 2])
    np.testing.assert_array_equal(w[:, 3], w[:, 4])
    np.testing.assert_array_equal(w[:, [0, 3, 5]].sum(axis=1), 3)
    assert np.any(np.all(w == [2, 2, 2, 0, 0, 1], axis=1))
    assert set(w.sum(axis=1)) == set(range(3, 10))
    assert len(set(w[:, y].sum(axis=1))) > 1  # no stratification inside clusters


def _literal_metrics(
    y: np.ndarray,
    p: np.ndarray,
    mask: np.ndarray,
    costs: Costs,
) -> dict[str, float]:
    """Slow one-draw oracle: physical row duplication before every metric."""
    tp = np.count_nonzero(y & mask)
    fp = np.count_nonzero(~y & mask)
    fn = np.count_nonzero(y & ~mask)
    tn = np.count_nonzero(~y & ~mask)

    def ratio(num: float, denom: int) -> float:
        return num / denom if denom else np.nan

    clips = np.clip(p, 1e-15, 1 - 1e-15)
    mixed = 0 < np.count_nonzero(y) < y.size
    coverage = (p >= 0) & (p <= 1)
    gaps = []
    for i in range(10):
        rows = coverage & (p >= i / 10) & ((p < (i + 1) / 10) if i < 9 else (p <= 1))
        if np.any(rows):
            gaps.append(np.count_nonzero(rows) * abs(np.mean(p[rows]) - np.mean(y[rows])))
    return {
        "accuracy": (tp + tn) / y.size,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "alert_rate": (tp + fp) / y.size,
        "roc_auc": roc_auc_score(y, p) if mixed else np.nan,
        "average_precision": average_precision_score(y, p) if mixed else np.nan,
        "brier": float(np.mean((p - y) ** 2)),
        "ece": sum(gaps) / y.size,
        "log_loss": float(
            np.mean([-np.log(q if event else 1 - q) for event, q in zip(y, clips, strict=True)])
        ),
        "expected_cost": (tp * costs.tp + fp * costs.fp + fn * costs.fn + tn * costs.tn) / y.size,
    }


@pytest.mark.parametrize("grouped", [False, True])
def test_bootstrap_metrics_match_repeated_rows_with_shared_draws_and_score_ties(
    grouped: bool,
) -> None:
    y = np.array([0, 0, 0, 1, 0, 1, 1, 0], dtype=bool)
    scores = {
        "A": np.array([0.1, 0.4, 0.7, 0.4, 0.7, 0.7, 0.9, 0.1]),
        "B": np.array([0.2, 0.6, 0.6, 0.9, 0.2, 0.6, 0.2, 0.9]),
    }
    groups = np.array([0, 0, 1, 2, 2, 2, 3, 4])
    costs = Costs(tp=-2, fp=3, fn=5, tn=1)
    settings = EvalConfig(seed=17, bootstrap_rounds=100, threshold=0.6, costs=costs)
    frame = pl.DataFrame({"y": y, **scores, "group": groups})
    dataset = load_dataset(
        frame,
        y_true="y",
        models={"A": "A", "B": "B"},
        group_col="group" if grouped else None,
    )
    point = solve(
        "B", prepare_scores(y, scores["B"]), "top_k", capacity_percent=37.5, costs=costs
    ).point
    assert point is not None
    context = prepare_context(dataset, settings, {"B": point})
    observed = bootstrap_metrics(context)
    weights = _weights(y, groups if grouped else None, rounds=100, seed=17)
    assert set(observed) == set(scores)
    for model, p in scores.items():
        expected: dict[str, list[float]] = {}
        # B uses its original three alerts, including only the earliest .60 tie;
        # a cluster draw may bring more or fewer selected rows than the original share.
        active = p >= 0.6 if model == "A" else np.isin(np.arange(y.size), [1, 3, 7])
        for w in weights:
            idx = np.repeat(np.arange(y.size), w)
            for metric, value in _literal_metrics(y[idx], p[idx], active[idx], costs).items():
                expected.setdefault(metric, []).append(value)
        assert set(expected) == set(observed[model])
        for metric, values in expected.items():
            np.testing.assert_allclose(
                observed[model][metric],
                values,
                atol=1e-13,
                rtol=0,
                equal_nan=True,
                err_msg=f"{model} {metric}",
            )


def test_large_row_kernel_agrees_with_literal_duplicate_rows() -> None:
    # More than 4096 independent units exercises the linear-memory kernel.
    row = np.arange(4101)
    y = (row % 5) == 0
    p = (row % 7) / 6
    settings = EvalConfig(seed=19, bootstrap_rounds=5)
    dataset = load_dataset(pl.DataFrame({"y": y, "p": p}), y_true="y", models={"A": "p"})
    got = bootstrap_metrics(prepare_context(dataset, settings))["A"]
    for i, w in enumerate(draw_weights(y, None, 5, 19)):
        idx = np.repeat(row, w)
        literal = _literal_metrics(y[idx], p[idx], p[idx] >= 0.5, settings.costs)
        for metric, expected in literal.items():
            assert got[metric][i] == pytest.approx(expected, rel=0, abs=1e-13), metric


def test_rare_cluster_class_draws_are_discarded_per_metric_not_globally() -> None:
    y = np.array([True] + [False] * 9)
    groups = np.arange(10)
    scores_a = np.linspace(0.2, 0.4, 10)
    scores_b = np.linspace(0.4, 0.2, 10)
    config = EvalConfig(bootstrap_rounds=500, seed=42)
    report = evaluate(
        pl.DataFrame({"y": y, "a": scores_a, "b": scores_b, "group": groups}),
        y_true="y",
        models={"A": "a", "B": "b"},
        group_col="group",
        config=config,
    )
    observed = _weights(y, groups, rounds=500, seed=42)
    valid = int(np.count_nonzero((observed[:, 0] > 0) & (observed[:, 0] < 10)))
    assert 50 <= valid < 400
    for model in ("A", "B"):
        metrics = report.leaderboard[model]
        for name in ("roc_auc", "average_precision"):
            assert metrics[name].value is not None
            assert metrics[name].interval is None
            assert metrics[name].valid_draws == valid
            assert metrics[name].requested_draws == 500
            assert metrics[name].seed == 42
            assert metrics[name].uncertainty_reason == "insufficient_valid_draws"
        for name in ("brier", "log_loss", "expected_cost"):
            interval = metrics[name].interval
            assert interval is not None and interval.valid_draws == 500
            assert interval.method == "cluster"
    comparison = report.compare("A", "B")
    assert comparison.deltas["roc_auc"].interval is None
    assert comparison.deltas["average_precision"].interval is None
    assert comparison.deltas["roc_auc"].valid_draws == valid
    assert comparison.deltas["roc_auc"].p_value is None
    interval = comparison.deltas["brier"].interval
    assert interval is not None and interval.valid_draws == 500
