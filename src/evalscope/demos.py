"""Deterministic synthetic predictions for the same loader used by real inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import expit

from .config import EvalConfig

_CREDIT_SEED = 20250301
_FRAUD_SEED = 20250402
_CREDIT_MODELS = ("baseline_lr", "gbdt_v1", "gbdt_calibrated")
_FRAUD_MODELS = ("fraud_v1", "fraud_v2")
_CREDIT_RHO = 0.77
_CREDIT_WIDTH = 2.6
_CUSTOMER_EFFECT = 0.30
# A 1.50 logit SD in the last 28 days gave early-minus-late AUC drops of
# 0.0571 and 0.0569 on independent development seeds 9101 and 9102.
_LATE_NOISE_SD = 1.50
_REGION_LEVELS = ("central", "north", "south", "east")

# Fit once by minimizing Bernoulli log loss for sigmoid(a + b * raw_gbdt_logit)
# on the independent 20k-row synthetic population from seed 9100, with the same
# latent, feature, outcome and shift streams below. No calibration is fit to the
# public demo population (or its held-out labels).
_CALIBRATION_OFFSET = -0.06218310396567907
_CALIBRATION_SLOPE = 0.5716797342895065


def _rngs(seed: int, count: int) -> tuple[np.random.Generator, ...]:
    return tuple(
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(count)
    )


def _dates(name: str, start: str, days: NDArray[np.int64]) -> pl.Series:
    first = int(np.datetime64(start, "D").astype(np.int64))
    return pl.Series(name, (first + days).astype(np.int32)).cast(pl.Date)


def _credit(seed: int) -> pl.DataFrame:
    customers = 4_000
    groups = np.repeat(np.arange(customers), 5)
    n = len(groups)
    latent, features, outcome, shift, region_rng, extras = _rngs(seed, 6)
    x, z = latent.normal(size=n), latent.normal(size=n)
    customer = latent.normal(size=customers)
    west = (features.random(customers) < 0.30)[groups]
    new = features.random(n) < 0.25
    tenure = np.where(
        new,
        features.integers(0, 3, n),
        features.choice([3, 4, 6, 9, 12, 18, 24, 36, 48, 60], n),
    )
    day = features.integers(0, 180, n)
    noise = features.integers(0, 48, n)
    region = np.where(west, "west", region_rng.choice(_REGION_LEVELS, size=customers)[groups])

    signal = -1.15 + _CREDIT_WIDTH * (_CREDIT_RHO * x + np.sqrt(1 - _CREDIT_RHO**2) * z)
    y = outcome.random(n) < expit(signal + _CUSTOMER_EFFECT * customer[groups])

    # Baseline sees only one slice of the signal. Integrate the unobserved random
    # effects rather than using an under-dispersed point guess for its forecast.
    mean = -1.15 + _CREDIT_WIDTH * _CREDIT_RHO * x
    sigma = np.sqrt(_CREDIT_WIDTH**2 * (1 - _CREDIT_RHO**2) + _CUSTOMER_EFFECT**2)
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    baseline = expit(mean[:, None] + np.sqrt(2.0) * sigma * nodes) @ (weights / np.sqrt(np.pi))

    incident = west & (tenure < 3)
    late_noise = _LATE_NOISE_SD * (day >= 152) * shift.normal(size=n)
    raw_logit = 1.45 * (signal - 2.40 * incident + late_noise) + 0.20
    gbdt = expit(raw_logit)
    calibrated = expit(_CALIBRATION_OFFSET + _CALIBRATION_SLOPE * raw_logit)

    # Neutral application fields are intentionally recorded in coarse reporting
    # bands. They give context without thousands of arbitrary split boundaries.
    amount = np.rint(extras.lognormal(9.40, 0.65, n)).astype(np.int64)
    income = np.rint(extras.lognormal(10.95, 0.55, n)).astype(np.int64)
    return pl.DataFrame(
        {
            "loan_id": [f"loan-{i:06d}" for i in range(n)],
            "customer_id": [f"customer-{i:04d}" for i in groups],
            "decision_date": _dates("decision_date", "2025-01-01", day),
            "defaulted": y.astype(np.uint8),
            "baseline_lr": baseline,
            "gbdt_v1": gbdt,
            "gbdt_calibrated": calibrated,
            "tenure_months": tenure,
            "region": region,
            "noise_band": [f"band-{i:02d}" for i in noise],
            "loan_amount": (amount // 10_000) * 10_000 + 5_000,
            "annual_income": (income // 25_000) * 25_000 + 12_500,
            "debt_to_income": np.floor(extras.beta(2.2, 6.0, n) * 5) / 5,
            "credit_utilization": np.floor(extras.beta(1.8, 3.5, n) * 5) / 5,
            "application_channel": extras.choice(["web", "branch", "partner"], n),
            "home_ownership": extras.choice(["rent", "mortgage", "own"], n),
            "loan_purpose": extras.choice(["auto", "home", "consolidation", "personal"], n),
            "prior_loans": np.minimum(extras.poisson(1.4, n), 3),
        }
    )


def _fraud(seed: int) -> pl.DataFrame:
    n = 25_000
    latent, scores, outcome, fields = _rngs(seed, 4)
    amount_signal, device_signal = latent.normal(size=(2, n))
    unusual = latent.random(n) < 0.035
    unseen_route = latent.random(n) < 0.025
    true_logit = (
        -6.25 + 1.40 * amount_signal + 1.15 * device_signal + 3.80 * unusual + 0.70 * unseen_route
    )
    y = outcome.random(n) < expit(true_logit)

    first = expit(
        -4.90
        + 1.60 * amount_signal
        + 3.05 * unusual
        + 0.45 * scores.normal(size=n)
        - 1.20 * unseen_route
    )
    second = expit(
        -5.25
        + 1.40 * amount_signal
        + 1.12 * device_signal
        + 3.75 * unusual
        + 0.30 * scores.normal(size=n)
        - 1.75 * unseen_route
    )
    # A production-like score quantizer gives the capacity solver an actual tie.
    # The floor retains finite confidence for very low scores, including misses.
    first = np.maximum(0.001, np.round(first / 0.02) * 0.02)
    second = np.maximum(0.001, np.round(second / 0.02) * 0.02)

    return pl.DataFrame(
        {
            "transaction_id": [f"txn-{i:07d}" for i in range(n)],
            "transaction_date": _dates("transaction_date", "2025-02-01", fields.integers(0, 60, n)),
            "is_fraud": y.astype(np.uint8),
            "fraud_v1": first,
            "fraud_v2": second,
            "transaction_amount": np.round(np.exp(3.80 + 0.85 * amount_signal), 2),
            "device_age_days": np.rint(np.exp(3.40 - 0.65 * device_signal)).astype(np.int64),
            "unusual_velocity": unusual,
            "routing_channel": np.where(unseen_route, "new-route", "established"),
            "merchant_category": fields.choice(["retail", "travel", "digital", "food"], n),
            "hour_of_day": fields.integers(0, 24, n),
            "card_present": fields.random(n) < 0.45,
        }
    )


def _six() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["r1", "r2", "r3", "r4", "r5", "r6"],
            "y": [1, 1, 1, 0, 0, 0],
            "A": [0.9, 0.4, 0.2, 0.8, 0.3, 0.1],
            "B": [0.85, 0.7, 0.1, 0.4, 0.6, 0.05],
        }
    )


def preset_inputs(name: str, *, seed: int | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return raw predictions and normal ``evaluate``/``launch`` keyword options.

    The optional seed changes the generated population, not the analysis seed.
    ``six-row`` is a fixed fixture, independent of the seed.
    """
    if name == "credit-showdown":
        frame = _credit(_CREDIT_SEED if seed is None else seed)
        return frame, {
            "display_name": name,
            "y_true": "defaulted",
            "id_col": "loan_id",
            "group_col": "customer_id",
            "time_col": "decision_date",
            "models": {model: model for model in _CREDIT_MODELS},
            "config": EvalConfig(
                active_model="gbdt_v1",
                default_pair=("baseline_lr", "gbdt_v1"),
                slice_lens="fnr",
            ),
        }
    if name == "imbalanced-fraud":
        frame = _fraud(_FRAUD_SEED if seed is None else seed)
        return frame, {
            "display_name": name,
            "y_true": "is_fraud",
            "id_col": "transaction_id",
            "time_col": "transaction_date",
            "models": {model: model for model in _FRAUD_MODELS},
            "config": EvalConfig(active_model="fraud_v2", default_pair=_FRAUD_MODELS),
        }
    if name == "six-row":
        return _six(), {
            "display_name": name,
            "y_true": "y",
            "id_col": "id",
            "models": {"A": "A", "B": "B"},
            "config": EvalConfig(active_model="A", default_pair=("A", "B")),
        }
    raise ValueError(
        f"Unknown demo preset: {name!r}. Choose credit-showdown, imbalanced-fraud, or six-row."
    )
