"""E5 acceptance oracles for frozen discovery and held-out inference."""

from decimal import Decimal
from math import ceil, comb, log, sqrt

import numpy as np
import polars as pl
import pytest
from scipy.stats import fisher_exact

from evalscope import EvalConfig
from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.slice_discovery import Partition, discover, partition
from evalscope.metrics.slice_inference import bh_adjust, verify_family, wilson
from evalscope.metrics.slices import run_slices
from evalscope.metrics.thresholds import prepare_scores, solve
from evalscope.models import Interval, PredicateNode, SliceRun
from evalscope.predicates import predicate_expr


def _binary_oracle() -> tuple[np.ndarray, np.ndarray]:
    badness = np.array([1] * 40 + [0] * 40 + [1] * 20 + [0] * 100, dtype=float)
    member = np.arange(len(badness)) < 80
    return badness, member


def _wilson_reference(successes: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - radius, center + radius


def _orders(sample: np.ndarray) -> tuple[float, float]:
    sorted_sample = np.sort(sample[np.isfinite(sample)])
    k = ceil(Decimal("0.025") * (len(sorted_sample) + 1)) - 1
    return float(sorted_sample[k - 1]), float(sorted_sample[-k])


def _bounds(interval: Interval | None) -> tuple[float, float]:
    assert interval is not None
    return interval.lower, interval.upper


def test_unclustered_oracle_verifies_20_point_lift_with_distinct_intervals() -> None:
    badness, member = _binary_oracle()
    config = EvalConfig(seed=53)
    (evidence,) = verify_family(badness, [member], binary=True, groups=None, config=config)
    assert (evidence.support, evidence.complement) == (80, 120)
    assert (evidence.mean, evidence.baseline, evidence.lift) == pytest.approx((0.5, 0.3, 0.2))
    assert evidence.lift == pytest.approx((120 / 200) * (0.5 - 20 / 120))
    assert wilson(40, 80) == pytest.approx(_wilson_reference(40, 80), abs=1e-14, rel=0)
    assert _bounds(evidence.rate_interval) == pytest.approx(
        _wilson_reference(40, 80),
        abs=1e-14,
        rel=0,
    )
    rng = np.random.default_rng(config.seed)
    slow = []
    for _ in range(config.inference_rounds):
        sample = rng.integers(len(badness), size=len(badness))
        loss, inside = badness[sample], member[sample]
        if inside.any():
            slow.append(loss[inside].mean() - loss.mean())
    assert evidence.valid_draws == len(slow) == config.inference_rounds
    assert _bounds(evidence.lift_interval) == pytest.approx(
        _orders(np.asarray(slow)),
        abs=1e-14,
        rel=0,
    )
    assert _bounds(evidence.lift_interval)[0] > 0
    assert evidence.rate_interval is not None and evidence.lift_interval is not None
    assert evidence.rate_interval.method == "wilson_descriptive"
    assert evidence.lift_interval.method == "joint_row_bootstrap"
    assert evidence.method == "fisher_exact"
    assert evidence.p_value == pytest.approx(
        fisher_exact([[40, 40], [20, 100]], alternative="greater").pvalue,
        abs=1e-14,
        rel=0,
    )
    assert evidence.q_value == evidence.p_value
    assert evidence.verified


def test_bh_restores_order_and_counts_unsupported_rules_in_frozen_family() -> None:
    raw = [0.001, 0.020, 0.040, 0.900]
    q = bh_adjust(raw)
    np.testing.assert_allclose(q, [0.004, 0.04, 0.16 / 3, 0.9], rtol=0, atol=1e-15)
    assert q[2] > 0.05 > raw[2]
    order = [2, 0, 3, 1]
    np.testing.assert_allclose(bh_adjust([raw[i] for i in order]), q[order], rtol=0, atol=1e-15)

    badness, member = _binary_oracle()
    full = verify_family(
        badness,
        [member, np.arange(len(member)) < 79, np.ones(len(member), dtype=bool)],
        binary=True,
        groups=None,
        config=EvalConfig(min_slice_support=80),
    )
    assert len(full) == 3
    at_floor, below, no_complement = full
    assert at_floor.support == 80 and at_floor.verified
    assert at_floor.q_value == pytest.approx(3 * at_floor.p_value, rel=0, abs=1e-15)
    assert below.support == 79 and no_complement.complement == 0
    for failed in (below, no_complement):
        assert not failed.verified
        assert failed.reasons
        assert failed.p_value is None
        assert failed.q_value == 1.0


def test_positive_lift_interval_is_not_enough_when_full_family_fdr_fails() -> None:
    badness = np.array([1] * 24 + [0] * 56 + [1] * 20 + [0] * 100)
    rows = np.arange(len(badness))
    member = rows < 80
    (alone,) = verify_family(badness, [member], binary=True, config=EvalConfig())
    assert alone.verified and alone.p_value is not None and alone.p_value < 0.05
    full = verify_family(
        badness,
        [member, rows < 11, rows >= 195],
        binary=True,
        config=EvalConfig(),
    )
    tested = full[0]
    assert _bounds(tested.lift_interval)[0] > 0
    assert tested.p_value == alone.p_value
    assert tested.q_value == pytest.approx(3 * alone.p_value)
    assert not tested.verified and tested.reasons == ("failed_fdr",)
    assert [candidate.q_value for candidate in full[1:]] == [1.0, 1.0]
    (at_boundary,) = verify_family(
        badness,
        [member],
        binary=True,
        config=EvalConfig(fdr=alone.p_value),
    )
    assert at_boundary.q_value == alone.p_value
    assert not at_boundary.verified and at_boundary.reasons == ("failed_fdr",)


def _group_layout(lifts: np.ndarray, per_side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced sides within each cluster; concentrate skew in the cluster contrasts only."""
    n_groups = len(lifts)
    groups = np.repeat(np.arange(n_groups), 2 * per_side)
    member = np.tile(np.arange(2 * per_side) < per_side, n_groups)
    complement_means = np.where(lifts < 0, 0.95, 0.1)
    badness = complement_means[groups] + np.where(member, 2 * lifts[groups], 0.0)
    return badness, member, groups


def test_kish_support_and_fdr_resolution_guard_are_separate() -> None:
    sizes = np.array([20, 10, 10, 10, 10, 10])
    groups = np.repeat(np.arange(len(sizes)), sizes + 10)
    member = np.concatenate([np.arange(n + 10) < n for n in sizes])
    badness = np.where(member, 0.7, 0.1)
    (uneven,) = verify_family(
        badness,
        [member],
        binary=False,
        groups=groups,
        config=EvalConfig(min_verification_groups=6),
    )
    kish = 70**2 / (20**2 + 5 * 10**2)
    assert uneven.effective_slice_groups == pytest.approx(kish)
    assert uneven.effective_complement_groups == 6
    assert 2 ** (-kish) < 0.05  # only the configured group-count floor can fail
    assert "insufficient_cluster_support" in uneven.reasons
    assert uneven.p_value is None

    balanced, member, groups = _group_layout(np.array([0.025, 0.075] * 3), 40)
    # M=4 and Kish=6 clears the relaxed count but not 4 * 2^-6 >= .05.
    masks = [np.roll(member, k) for k in range(4)]
    guarded = verify_family(
        balanced,
        masks,
        binary=False,
        groups=groups,
        config=EvalConfig(min_verification_groups=1),
    )
    assert len(guarded) == 4
    for result in guarded:
        assert result.effective_slice_groups == result.effective_complement_groups == 6
        assert result.p_value is None and not result.verified
        assert result.q_value == 1.0
        assert "insufficient_cluster_support" in result.reasons


def test_six_cluster_skewed_true_null_guard() -> None:
    support = np.array([0.025, 0.075, -0.45])
    probability = np.array([0.45, 0.45, 0.10])
    assert float(support @ probability) == pytest.approx(0, abs=1e-15)
    assert float(probability[:2].sum() ** 6) == pytest.approx(0.531441)
    # A run with no rare negative outlier has a visibly positive observed lift.
    badness, member, groups = _group_layout(np.array([0.025, 0.075] * 3), 40)
    (result,) = verify_family(
        badness,
        [member],
        binary=False,
        groups=groups,
        config=EvalConfig(),
    )
    assert result.lift == pytest.approx(0.05)
    assert result.effective_slice_groups == result.effective_complement_groups == 6
    assert not result.verified and result.p_value is None and result.q_value == 1.0
    assert "insufficient_cluster_support" in result.reasons


def test_grouped_skewed_loss_oracle_is_verified_with_studentized_lift() -> None:
    group_delta = np.array([0.01] * 36 + [0.41] * 4)
    badness, member, groups = _group_layout(group_delta, 5)
    config = EvalConfig()
    (result,) = verify_family(badness, [member], binary=False, groups=groups, config=config)
    assert (result.support, result.complement) == (200, 200)
    assert (result.mean, result.baseline, result.lift) == pytest.approx((0.20, 0.15, 0.05))
    assert result.effective_slice_groups == result.effective_complement_groups == 40
    # Balanced sizes make the Hajek SE exactly the sample SD of the cluster
    # lifts divided by sqrt(G). Recompute this independently on physical copies.
    g = len(group_delta)
    rng = np.random.default_rng(config.seed)
    copies = group_delta[rng.integers(g, size=(config.inference_rounds, g))]
    replicate_lifts = copies.mean(axis=1)
    varied = np.ptp(copies, axis=1) > 0
    se = group_delta.std(ddof=1) / sqrt(g)
    d = group_delta.mean()
    t = (replicate_lifts[varied] - d) / (copies[varied].std(axis=1, ddof=1) / sqrt(g))
    lo, hi = _orders(t)
    assert result.valid_draws == len(t)
    assert _bounds(result.lift_interval) == pytest.approx(
        (d - hi * se, d - lo * se),
        abs=1e-13,
        rel=0,
    )
    assert _bounds(result.rate_interval) == pytest.approx(
        _orders(0.1 + 2 * replicate_lifts),
        abs=1e-14,
        rel=0,
    )
    assert result.rate_interval is not None and result.lift_interval is not None
    assert result.rate_interval.method == "cluster_mean_bootstrap"
    assert result.lift_interval.method == result.method == "studentized_cluster_bootstrap_t"
    assert result.p_value == (1 + np.count_nonzero(t >= d / se)) / (1 + len(t))
    assert result.lift_interval.lower > 0 and result.q_value < 0.05
    assert result.p_value == result.q_value
    assert result.verified


def test_zero_lift_with_ties_is_not_the_same_as_identically_zero_draws() -> None:
    # Sampling 6 groups from three +c and three -c gives K ~ Binomial(6, .5).
    assert sum(comb(6, k) for k in range(4)) / 2**6 == 21 / 32
    _, member, groups = _group_layout(np.array([0.125, -0.125] * 3), 40)
    badness = np.where(member, np.where(groups % 2, 0.25, 0.75), 0.5)
    config = EvalConfig(min_verification_groups=6)
    (balanced,) = verify_family(
        badness,
        [member],
        binary=False,
        groups=groups,
        config=config,
    )
    assert balanced.lift == pytest.approx(0, abs=1e-15)
    assert not balanced.verified
    draws = np.random.default_rng(config.seed).integers(6, size=(config.inference_rounds, 6))
    positive = np.count_nonzero(draws % 2 == 0, axis=1)
    valid = (positive != 0) & (positive != 6)  # all-identical copies have zero SE
    assert balanced.valid_draws == np.count_nonzero(valid)
    assert balanced.p_value == (1 + np.count_nonzero(positive[valid] >= 3)) / (1 + valid.sum())
    assert balanced.p_value is not None and 0.5 < balanced.p_value < 0.75

    (flat,) = verify_family(
        np.zeros_like(badness),
        [member],
        binary=False,
        groups=None,
        config=EvalConfig(),
    )
    assert _bounds(flat.lift_interval) == (0.0, 0.0)
    assert flat.p_value == flat.q_value == 1.0
    assert not flat.verified


def test_studentized_cluster_null_calibration_with_forty_groups() -> None:
    rng = np.random.default_rng(3191)
    group_types = rng.choice([0.025, 0.075, -0.45], p=[0.45, 0.45, 0.1], size=(160, 40))
    verified = 0
    estimable = 0
    for index, differences in enumerate(group_types):
        loss, member, groups = _group_layout(differences, 5)
        (result,) = verify_family(
            loss,
            [member],
            binary=False,
            groups=groups,
            config=EvalConfig(seed=index),
        )
        assert result.effective_slice_groups == result.effective_complement_groups == 40
        verified += result.verified
        estimable += result.p_value is not None
    assert estimable >= 150  # cannot pass by refusing to test valid nulls
    assert verified / len(group_types) <= 0.05


def _plant() -> tuple[pl.DataFrame, Partition, np.ndarray, np.ndarray]:
    n = 800
    y = np.arange(n) % 2 == 1
    assignment = partition(y, None, 42)
    names = np.empty(n, dtype="<U8")
    for half in (assignment.discovery, assignment.verification):
        for label in (False, True):
            indices = np.flatnonzero(half & (y == label))
            names[indices[:50]] = "weak"
            names[indices[50:125]] = "clean_1"
            names[indices[125:]] = "clean_2"
    bad = names == "weak"
    p = np.where(y ^ bad, 0.9, 0.1)
    return pl.DataFrame({"y": y, "p": p, "cohort": names}), assignment, bad, y


def _mask(frame: pl.DataFrame, predicate: PredicateNode) -> np.ndarray:
    return frame.select(predicate_expr(predicate)).to_series().fill_null(False).to_numpy()


def test_discovery_is_frozen_when_only_verification_values_and_outcomes_change() -> None:
    frame, assignment, bad, y = _plant()
    x = np.arange(frame.height, dtype=float) % 23
    start = frame.with_columns(pl.Series("numeric", x))
    changed_y = np.where(assignment.verification, ~y, y)
    changed = start.with_columns(
        pl.Series("y", changed_y),
        pl.Series("numeric", np.where(assignment.verification, x + 1e6, x)),
        pl.Series(
            "cohort", np.where(assignment.verification, "unseen", frame["cohort"].to_numpy())
        ),
    )
    config = EvalConfig()
    features = ("cohort", "numeric")
    candidates, notes = discover(
        start,
        features,
        bad,
        assignment.discovery,
        full_discovery_n=int(assignment.discovery.sum()),
        config=config,
    )
    changed_candidates, changed_notes = discover(
        changed,
        features,
        changed_y != (start["p"].to_numpy() >= 0.5),
        assignment.discovery,
        full_discovery_n=int(assignment.discovery.sum()),
        config=config,
    )
    assert candidates and {"tree", "scan"} <= {s for c in candidates for s in c.sources}
    assert candidates == changed_candidates and notes == changed_notes

    results = []
    for data in (start, changed):
        ctx = prepare_context(load_dataset(data, y_true="y", models={"A": "p"}), config)
        results.append(
            run_slices(ctx, model="A", lens="overall_error", pair=None, assignment=assignment)
        )
    first, second = results
    assert first.partition_id == second.partition_id == assignment.identity
    assert first.family_size == second.family_size == len(candidates)

    def frozen(run: SliceRun) -> list[tuple[object, ...]]:
        return [
            (r.predicate, r.sources, r.discovery_support, r.discovery_mean, r.discovery_lift)
            for r in run.results
        ]

    assert frozen(first) == frozen(second)
    assert any(r.status == "verified" for r in first.results)
    assert all(r.status != "verified" for r in second.results)


def test_group_partition_never_splits_entities_and_reports_uneven_half_sizes() -> None:
    groups = np.repeat(np.arange(7), [150, 25, 15, 10, 8, 6, 6])
    y = np.arange(groups.size) % 2 == 1
    p = np.where(y, 0.75, 0.25)
    data = pl.DataFrame({"y": y, "p": p, "group": groups, "constant": ["x"] * len(y)})
    dataset = load_dataset(data, y_true="y", models={"A": "p"}, group_col="group")
    assignment = partition(dataset.y, dataset.groups, 42)
    assert assignment.reason is None
    d, v = assignment.discovery, assignment.verification
    assert np.all(d ^ v)
    assert set(groups[d]).isdisjoint(set(groups[v]))
    assert d.sum() != v.sum()
    ctx = prepare_context(dataset, EvalConfig())
    run = run_slices(ctx, model="A", lens="overall_error", pair=None, assignment=assignment)
    assert (run.discovery_rows, run.verification_rows) == (d.sum(), v.sum())
    assert (run.discovery_eligible, run.verification_eligible) == (d.sum(), v.sum())
    assert run.discovery_groups == len(set(groups[d]))
    assert run.verification_groups == len(set(groups[v]))
    assert run.discovery_prevalence == pytest.approx(y[d].mean())
    assert run.verification_prevalence == pytest.approx(y[v].mean())
    assert run.seed == 42 and run.partition_id == assignment.identity
    repeated = partition(dataset.y, dataset.groups, 42)
    assert repeated.identity == assignment.identity
    np.testing.assert_array_equal(repeated.discovery, d)
    assert partition(dataset.y, dataset.groups, 43).identity != assignment.identity
    assert partition(dataset.y, np.roll(groups, 1), 42).identity != assignment.identity
    with pytest.raises(ValueError, match="split an entity"):
        run_slices(ctx, assignment=Partition(y, ~y, "invalid-split", None))


def test_planted_cohort_verifies_but_discovery_only_signal_stays_visible() -> None:
    frame, assignment, bad, y = _plant()
    good_ctx = prepare_context(load_dataset(frame, y_true="y", models={"A": "p"}))
    planted = run_slices(
        good_ctx,
        model="A",
        lens="overall_error",
        pair=None,
        assignment=assignment,
    )
    matching = [r for r in planted.results if np.array_equal(_mask(frame, r.predicate), bad)]
    assert len(matching) == 1
    (rule,) = matching
    assert set(rule.sources) == {"scan", "tree"}
    assert rule.status == "verified" and rule.family_size == planted.family_size
    assert rule.discovery_support == rule.verification_support == 100
    assert rule.verification_fraction == 0.25 and rule.complement_support == 300
    assert rule.lift is not None and rule.lift.value == pytest.approx(0.75)
    assert rule.lift.interval is not None and rule.lift.interval.lower > 0
    assert rule.q_value is not None and rule.q_value < 0.05
    assert rule.partition_seed == planted.seed == 42 and rule.partition_id == assignment.identity
    assert SliceRun.model_validate_json(planted.model_dump_json()) == planted

    # Exactly 25% errors in the planted cohort and its complement on Verification.
    flat = np.zeros(frame.height, dtype=bool)
    for member in (bad, ~bad):
        rows = np.flatnonzero(assignment.verification & member)
        flat[rows[: len(rows) // 4]] = True
    changed_predictions = np.where(assignment.discovery, bad, flat) ^ y
    flat_frame = frame.with_columns(pl.Series("p", np.where(changed_predictions, 0.9, 0.1)))
    flat_ctx = prepare_context(load_dataset(flat_frame, y_true="y", models={"A": "p"}))
    unconfirmed = run_slices(
        flat_ctx,
        model="A",
        lens="overall_error",
        pair=None,
        assignment=assignment,
    )
    assert unconfirmed.family_size == planted.family_size
    (flat_rule,) = [r for r in unconfirmed.results if r.predicate == rule.predicate]
    assert flat_rule.status == "exploratory" and flat_rule.reasons
    assert flat_rule.discovery_lift == rule.discovery_lift
    assert flat_rule.lift is not None and flat_rule.lift.value == 0.0
    assert flat_rule.lift.interval is not None and flat_rule.lift.interval.lower <= 0


@pytest.mark.parametrize(("lens", "klass"), [("fnr", True), ("fpr", False)])
def test_class_specific_lenses_count_only_eligible_members_and_guard_both_halves(
    lens: str,
    klass: bool,
) -> None:
    frame, assignment, weak_rows, y = _plant()
    ctx = prepare_context(load_dataset(frame, y_true="y", models={"A": "p"}))
    result = run_slices(ctx, model="A", lens=lens, pair=None, assignment=assignment)
    assert result.discovery_rows == result.verification_rows == 400
    assert result.discovery_eligible == result.verification_eligible == 200
    (weak,) = [r for r in result.results if np.array_equal(_mask(frame, r.predicate), weak_rows)]
    assert weak.discovery_support == weak.verification_support == 50
    assert weak.complement_support == 150 and weak.verification_fraction == 0.25
    assert weak.status == "verified"
    assert weak.baseline is not None and weak.baseline.value == 0.25
    assert weak.slice_estimate is not None and weak.slice_estimate.value == 1.0

    # Missing the target class on either side is an unavailable holdout.
    for d in (y, ~y):
        unsupported = Partition(d, ~d, "forced-disjoint-class-halves", None)
        missing = run_slices(ctx, model="A", lens=lens, pair=None, assignment=unsupported)
        assert sorted((missing.discovery_eligible, missing.verification_eligible)) == [0, 400]
        assert missing.reason
        assert all(r.status != "verified" for r in missing.results)
        if missing.verification_eligible == 0:
            assert missing.results and all(r.verification_support == 0 for r in missing.results)
        assert ("positive" if klass else "negative") in missing.reason.lower()


def test_model_b_regression_replays_six_row_only_a_right_over_all_rows(
    six_row_oracle: pl.DataFrame,
) -> None:
    # Embed each six-row pattern equally in both halves to clear the 50-member floor.
    frame = pl.concat([six_row_oracle] * 120).rename({"id": "pattern"})
    d = np.arange(frame.height) < frame.height // 2
    fixed = Partition(d, ~d, "fixed-six-row-copies", None)
    ctx = prepare_context(load_dataset(frame, y_true="y", models={"A": "A", "B": "B"}))
    for pair, regressed in ((("A", "B"), {"r5"}), (("B", "A"), {"r2", "r4"})):
        result = run_slices(
            ctx, model=pair[1], lens="model_b_regression", pair=pair, assignment=fixed
        )
        assert result.pair == pair
        assert result.verification_eligible == 360
        predicted_patterns = set()
        for rule in result.results:
            assert rule.baseline is not None
            assert rule.baseline.value == pytest.approx(len(regressed) / 6)
            members = _mask(frame, rule.predicate)
            if rule.slice_estimate is not None and rule.slice_estimate.value == 1:
                predicted_patterns.update(frame.filter(members)["pattern"].to_list())
        assert predicted_patterns == regressed


@pytest.mark.parametrize(
    ("lens", "slice_loss", "complement_loss"),
    [
        ("brier", (0.9**2 + 0.75**2) / 2, (0.15**2 + 0.1**2) / 2),
        ("log_loss", -(log(0.1) + log(0.25)) / 2, -(log(0.85) + log(0.9)) / 2),
    ],
)
def test_probability_loss_lenses_use_eligible_loss_and_signed_calibration_bias(
    lens: str,
    slice_loss: float,
    complement_loss: float,
) -> None:
    frame, assignment, member, y = _plant()
    scores = np.where(member, np.where(y, 0.25, 0.9), np.where(y, 0.9, 0.15))
    frame = frame.with_columns(pl.Series("p", scores))
    ctx = prepare_context(load_dataset(frame, y_true="y", models={"A": "p"}))
    result = run_slices(ctx, model="A", lens=lens, pair=None, assignment=assignment)
    (rule,) = [
        candidate
        for candidate in result.results
        if np.array_equal(_mask(frame, candidate.predicate), member)
    ]
    assert result.discovery_eligible == result.verification_eligible == 400
    assert rule.status == "verified" and rule.verification_support == 100
    assert rule.method == "joint_row_bootstrap"
    assert rule.slice_estimate is not None and rule.slice_estimate.interval is not None
    assert rule.slice_estimate.interval.method == "row_mean_bootstrap"
    assert rule.slice_estimate.value == pytest.approx(slice_loss, rel=0, abs=1e-14)
    base = 0.25 * slice_loss + 0.75 * complement_loss
    assert rule.baseline is not None and rule.baseline.value == pytest.approx(base, abs=1e-14)
    assert rule.lift is not None and rule.lift.value == pytest.approx(slice_loss - base)
    assert rule.calibration_bias == pytest.approx((0.9 - 0.75) / 2)


def test_tuned_and_retuned_points_cannot_be_called_verified() -> None:
    frame, assignment, _, y = _plant()
    dataset = load_dataset(frame, y_true="y", models={"A": "p"})
    fixed_ctx = prepare_context(dataset)
    predeclared = run_slices(
        fixed_ctx,
        model="A",
        lens="overall_error",
        pair=None,
        assignment=assignment,
    )
    assert any(r.status == "verified" for r in predeclared.results)
    retuned = run_slices(
        fixed_ctx,
        model="A",
        lens="overall_error",
        pair=None,
        assignment=assignment,
        retuned=True,
    )
    assert retuned.family_size == predeclared.family_size
    assert all(r.status == "exploratory" and r.reasons for r in retuned.results)
    assert any("retun" in reason.lower() for r in retuned.results for reason in r.reasons)

    p = frame["p"].to_numpy()
    tuned_point = solve("A", prepare_scores(y, p), "max_f1").point
    assert tuned_point is not None
    tuned_ctx = prepare_context(dataset, operating_points={"A": tuned_point})
    tuned = run_slices(tuned_ctx, model="A", lens="overall_error", pair=None, assignment=assignment)
    assert tuned.operating_points["A"] == tuned_point
    assert tuned.results
    assert all(r.status == "exploratory" and r.reasons for r in tuned.results)
    assert any("full" in reason.lower() for r in tuned.results for reason in r.reasons)

    d = assignment.discovery
    learned = solve("A", prepare_scores(y[d], p[d]), "max_f1").point
    assert learned is not None
    frozen = learned.model_copy(update={"provenance": "discovery_solved"})
    discovery_only = run_slices(
        prepare_context(dataset, operating_points={"A": frozen}),
        lens="overall_error",
        assignment=assignment,
    )
    assert discovery_only.operating_points["A"] == frozen
    assert any(rule.status == "verified" for rule in discovery_only.results)


def test_empty_halves_constant_features_and_hard_loss_are_explained() -> None:
    frame, assignment, _, y = _plant()
    constant = frame.with_columns(pl.lit("all the same").alias("cohort"))
    ctx = prepare_context(load_dataset(constant, y_true="y", models={"A": "p"}))
    no_candidates = run_slices(
        ctx, model="A", lens="overall_error", pair=None, assignment=assignment
    )
    assert no_candidates.family_size == 0 and not no_candidates.results
    assert no_candidates.reason or no_candidates.notes

    empty = Partition(np.ones_like(y), np.zeros_like(y), "empty-verification", None)
    empty_run = run_slices(ctx, model="A", lens="overall_error", pair=None, assignment=empty)
    assert empty_run.verification_rows == empty_run.verification_eligible == 0
    assert not empty_run.results and empty_run.reason

    hard_frame = frame.with_columns((pl.col("p") >= 0.5).alias("hard"))
    hard_ctx = prepare_context(load_dataset(hard_frame, y_true="y", models={"H": "hard"}))
    for lens in ("brier", "log_loss"):
        unsupported = run_slices(hard_ctx, model="H", lens=lens, pair=None, assignment=assignment)
        assert not unsupported.results and unsupported.reason
        assert "probab" in unsupported.reason.lower()
