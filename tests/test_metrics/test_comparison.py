"""Ordered paired report and McNemar acceptance oracles for E4."""

import math

import numpy as np
import polars as pl
import pytest
from scipy.stats import binomtest, chi2

from evalscope import EvalConfig, EvaluationReport, evaluate
from evalscope.config import Costs
from evalscope.metrics.comparison import mcnemar

_METRICS = ("roc_auc", "average_precision", "brier", "log_loss", "f1", "expected_cost")


@pytest.mark.parametrize(("b", "c"), [(0, 0), (2, 1), (20, 4), (20, 5), (12, 13), (0, 25)])
def test_mcnemar_exact_24_vs_continuity_corrected_25(b: int, c: int) -> None:
    result = mcnemar(b, c)
    n = b + c
    assert result.discordant == n
    if not n:
        assert result.p_value == 1.0
    elif n < 25:
        assert result.method == "exact"
        assert result.p_value == pytest.approx(binomtest(b, n, 0.5).pvalue, abs=1e-15, rel=0)
    else:
        statistic = max(abs(b - c) - 1, 0) ** 2 / n
        assert result.method == "continuity_corrected"
        assert result.p_value == pytest.approx(chi2.sf(statistic, 1), abs=1e-15, rel=0)
    assert result.p_value == mcnemar(c, b).p_value
    assert result.note is None


def test_clustered_mcnemar_is_still_row_level_and_flags_dependence() -> None:
    plain = mcnemar(20, 5)
    clustered = mcnemar(20, 5, clustered=True)
    assert clustered.p_value == plain.p_value and clustered.method == plain.method
    assert clustered.note
    assert all(word in clustered.note.lower() for word in ("independent", "cluster", "bootstrap"))


def test_six_row_paired_report_has_all_six_estimates_and_inverts_on_reordering(
    six_row_oracle: pl.DataFrame,
) -> None:
    settings = EvalConfig(seed=712, costs=Costs(fp=1, fn=5))
    report = evaluate(
        six_row_oracle,
        y_true="y",
        models={"A": "A", "B": "B"},
        id_col="id",
        config=settings,
    )
    ab = report.compare("A", "B")
    ba = report.compare("B", "A")
    assert report.comparisons[0] == ab
    assert (ab.model_a, ab.model_b) == ("A", "B")
    assert (ba.model_a, ba.model_b) == ("B", "A")
    assert ab.quadrants == {"both_right": 2, "only_a_right": 1, "only_b_right": 2, "both_wrong": 1}
    assert ba.quadrants == {"both_right": 2, "only_a_right": 2, "only_b_right": 1, "both_wrong": 1}
    assert sum(ab.quadrants.values()) == sum(ba.quadrants.values()) == 6
    assert ab.mcnemar is not None and ab.mcnemar.p_value == 1
    assert ba.mcnemar is not None and ba.mcnemar.p_value == 1

    ys = six_row_oracle["y"].to_list()
    pa, pb = (six_row_oracle[name].to_list() for name in ("A", "B"))
    loss_delta = (
        math.fsum(
            math.log(a / b if y else (1 - a) / (1 - b)) for y, a, b in zip(ys, pa, pb, strict=True)
        )
        / 6
    )
    expected = (1 / 9, 1 / 9, -0.305 / 6, loss_delta, 4 / 15, -5 / 6)
    for metric, delta in zip(_METRICS, expected, strict=True):
        x, y = ab.deltas[metric], ba.deltas[metric]
        assert x.value == pytest.approx(delta, abs=1e-14, rel=0)
        assert y.value == pytest.approx(-delta, abs=1e-14, rel=0)
        assert x.direction == (
            "lower" if metric in ("brier", "log_loss", "expected_cost") else "higher"
        )
        assert x.interval is not None and y.interval is not None
        assert x.interval.valid_draws == y.interval.valid_draws == 500
        assert x.interval.method == y.interval.method == "stratified"
        assert (x.interval.lower, x.interval.upper) == (-y.interval.upper, -y.interval.lower)
        assert x.p_value is not None and x.p_value == y.p_value
        significant = x.interval.lower > 0 or x.interval.upper < 0
        assert significant == (x.p_value < 0.05)

    assert ab.scatter == tuple(zip(pa, pb, ys, strict=True))
    assert ba.scatter == tuple(zip(pb, pa, ys, strict=True))
    assert ab.delta_histogram is not None and ba.delta_histogram is not None
    expected_histogram, _ = np.histogram(np.subtract(pb, pa), bins=ab.delta_histogram.edges)
    assert ab.delta_histogram.counts == tuple(expected_histogram)
    assert ba.delta_histogram.counts == ab.delta_histogram.counts[::-1]


def test_identically_scored_models_have_zero_delta_zero_interval_and_p_one(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns(pl.col("A").alias("identical"))
    report = evaluate(frame, y_true="y", models={"A": "A", "copy": "identical"})
    pair = report.compare("A", "copy")
    assert pair.quadrants == {
        "both_right": 3,
        "both_wrong": 3,
        "only_a_right": 0,
        "only_b_right": 0,
    }
    assert pair.mcnemar is not None and pair.mcnemar.p_value == 1
    for metric in _METRICS:
        delta = pair.deltas[metric]
        assert delta.value == 0
        assert delta.interval is not None
        assert (delta.interval.lower, delta.interval.upper) == (0.0, 0.0)
        assert delta.interval.valid_draws == 500
        assert delta.p_value == 1


def test_skewed_ten_cluster_brier_uses_uncentered_order_statistics() -> None:
    y = np.tile([0, 1], 10)
    groups = np.repeat(np.arange(10), 2)
    loss_root = np.repeat([0.1] * 9 + [0.9], 2)
    b = np.where(y, 1 - loss_root, loss_root)
    frame = pl.DataFrame({"y": y, "A": y, "B": b, "cluster": groups})
    report = evaluate(
        frame,
        y_true="y",
        models={"A": "A:prob", "B": "B"},
        group_col="cluster",
        config=EvalConfig(seed=42, bootstrap_rounds=500),
    )
    pair = report.compare("A", "B")
    delta = pair.deltas["brier"]
    assert delta.value == pytest.approx(0.09, abs=1e-14, rel=0)
    assert delta.interval is not None
    assert delta.interval.valid_draws == 500
    # Each draw has Brier delta .01 + .08*K for K selections of the skewed cluster.
    assert (delta.interval.lower, delta.interval.upper) == pytest.approx(
        (0.01, 0.25),
        abs=1e-14,
        rel=0,
    )
    assert 0 < delta.interval.lower
    assert delta.interval.method == "cluster"
    assert delta.p_value == pytest.approx(2 / 501)
    assert delta.p_value < 0.05
    assert pair.mcnemar is not None and pair.mcnemar.note


def test_one_group_keeps_estimates_but_cannot_supply_cluster_intervals(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns(pl.lit("one").alias("group"))
    report = evaluate(frame, y_true="y", models={"A": "A", "B": "B"}, group_col="group")
    assert report.leaderboard["A"]["brier"].value == pytest.approx(1.75 / 6)
    assert report.leaderboard["A"]["brier"].interval is None
    pair = report.compare("A", "B")
    assert pair.quadrants is not None and sum(pair.quadrants.values()) == 6
    assert pair.deltas["brier"].value == pytest.approx(-0.305 / 6)
    assert pair.deltas["brier"].interval is None
    assert pair.deltas["brier"].p_value is None
    assert pair.deltas["brier"].valid_draws == 0
    assert pair.deltas["brier"].uncertainty_reason


def test_mixed_hard_prob_pair_retains_decision_deltas_and_explains_score_absence(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns((pl.col("B") >= 0.5).alias("hard"))
    report = evaluate(
        frame,
        y_true="y",
        models={"A": "A", "hard": "hard"},
        config=EvalConfig(costs=Costs(fp=1, fn=5)),
    )
    pair = report.compare("A", "hard")
    assert pair.quadrants is not None and sum(pair.quadrants.values()) == 6
    assert pair.quadrants["only_a_right"] == 1
    assert pair.quadrants["only_b_right"] == 2
    assert pair.deltas["f1"].value == pytest.approx(4 / 15)
    assert pair.deltas["expected_cost"].value == pytest.approx(-5 / 6)
    for metric in ("roc_auc", "average_precision", "log_loss", "brier"):
        delta = pair.deltas[metric]
        assert delta.value is None and delta.interval is None and delta.reason
    assert not pair.scatter and not pair.score_bins and not pair.delta_histogram
    assert pair.score_reason and "probab" in pair.score_reason.lower()


def test_bounded_scatter_and_redacted_aggregate_cover_different_populations() -> None:
    row = np.arange(301)
    a = row / 300
    b = ((row * 31 + 11) % 301) / 300
    truth = row % 2
    frame = pl.DataFrame({"y": truth, "A": a, "B": b})
    models = {"A": "A", "B": "B"}
    config = EvalConfig(seed=19, max_sample_rows=53, bootstrap_rounds=50)
    first = evaluate(frame, y_true="y", models=models, config=config).compare("A", "B")
    second = evaluate(frame, y_true="y", models=models, config=config).compare("A", "B")
    assert len(first.scatter) == 53
    assert len(set(first.scatter)) == 53
    assert first.scatter == second.scatter
    assert set(first.scatter) <= set(zip(a, b, truth, strict=True))
    assert first.score_bins is None
    assert first.delta_histogram is not None
    assert sum(first.delta_histogram.counts) == row.size

    private_config = config.model_copy(update={"no_samples": True})
    redacted = evaluate(frame, y_true="y", models=models, config=private_config)
    ab, ba = redacted.compare("A", "B"), redacted.compare("B", "A")
    assert redacted.privacy.redacted
    assert ab.scatter == ba.scatter == ()
    assert ab.delta_histogram == first.delta_histogram
    assert ab.score_bins is not None and ba.score_bins is not None
    independent, _, _ = np.histogram2d(a, b, bins=ab.score_bins.edges)
    np.testing.assert_array_equal(ab.score_bins.counts, independent)
    np.testing.assert_array_equal(ba.score_bins.counts, independent.T)
    assert independent.sum() == row.size


def test_report_round_trip_retains_default_pair_without_recomputing_uncaptured_pairs(
    six_row_oracle: pl.DataFrame,
) -> None:
    frame = six_row_oracle.with_columns((1 - pl.col("A")).alias("C"))
    model_specs = {"A": "A", "B": "B", "C": "C"}
    report = evaluate(frame, y_true="y", models=model_specs)
    assert list(report.leaderboard) == ["A", "B", "C"]
    assert (report.comparisons[0].model_a, report.comparisons[0].model_b) == ("A", "B")
    assert report.compare("C", "B").deltas["brier"].value is not None

    restored = EvaluationReport.model_validate_json(report.model_dump_json())
    for pair in report.comparisons:
        assert restored.compare(pair.model_a, pair.model_b) == pair
    for a, b in (("B", "A"), ("C", "B")):
        unavailable = restored.compare(a, b)
        assert unavailable.quadrants is None and not unavailable.deltas
        assert unavailable.reason and "original" in unavailable.reason.lower()


def test_one_model_report_has_no_pair_and_explains_missing_second_model(
    six_row_oracle: pl.DataFrame,
) -> None:
    report = evaluate(six_row_oracle, y_true="y", models={"A": "A"})
    assert tuple(report.leaderboard) == ("A",)
    assert not report.comparisons
    assert report.config.default_pair is None
    assert report.comparison_reason and "second" in report.comparison_reason.lower()
    unavailable = report.compare("A", "A")
    assert unavailable.reason == report.comparison_reason
    assert unavailable.quadrants is None
