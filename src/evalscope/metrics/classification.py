"""Point estimates and compact plotting coordinates for binary classification."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..chartdata import Curves
from ..config import Costs
from ..models import ConfusionCounts, MetricEstimate, ModelKind
from .thresholds import PreparedScores

LOG_EPSILON = 1e-15
HARD_REASON = "Hard predictions only — probability required."
ONE_CLASS_REASON = "Discrimination requires both truth classes."


def _plot(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[tuple[float, float], ...]:
    keep = np.linspace(0, x.size - 1, num=min(512, x.size), dtype=np.intp)
    return tuple((float(x[i]), float(y[i])) for i in keep)


def classify(
    y: ArrayLike,
    scores: ArrayLike,
    mask: ArrayLike,
    *,
    kind: ModelKind,
    costs: Costs,
    prepared: PreparedScores | None,
    objective: Literal["cost", "payoff"] = "cost",
) -> tuple[ConfusionCounts, dict[str, MetricEstimate], Curves]:
    truth = np.asarray(y, dtype=np.bool_)
    pred = np.asarray(mask, dtype=np.bool_)
    if truth.ndim != 1 or pred.shape != truth.shape or not truth.size:
        raise ValueError("expected nonempty aligned truth and decision vectors")
    n = truth.size
    pos = int(np.count_nonzero(truth))
    alerts = int(np.count_nonzero(pred))
    tp = int(np.count_nonzero(pred & truth))
    fp, fn = alerts - tp, pos - tp
    tn = n - pos - fp
    counts = ConfusionCounts(TP=tp, FP=fp, FN=fn, TN=tn)
    out: dict[str, MetricEstimate] = {}

    def add(
        name: str,
        value: float | None,
        denominator: int | None = n,
        *,
        direction: Literal["higher", "lower", "neither"] = "higher",
        unit: Literal["fraction", "unitless", "cost_per_row"] = "fraction",
        reason: str | None = None,
    ) -> None:
        out[name] = MetricEstimate(
            metric_id=name,
            value=value,
            support=n,
            denominator=denominator,
            direction=direction,
            unit=unit,
            reason=reason,
        )

    for name, numerator, denominator in (
        ("accuracy", tp + tn, n),
        ("precision", tp, alerts),
        ("recall", tp, pos),
        ("specificity", tn, n - pos),
        ("f1", 2 * tp, alerts + pos),
    ):
        add(
            name,
            numerator / denominator if denominator else None,
            denominator,
            reason=None if denominator else "Zero denominator.",
        )
    add("alert_rate", alerts / n, direction="neither")
    add(
        "expected_cost" if objective == "cost" else "expected_payoff",
        (tp * costs.tp + fp * costs.fp + fn * costs.fn + tn * costs.tn) / n,
        direction="lower" if objective == "cost" else "higher",
        unit="cost_per_row",
    )
    if kind == "hard":
        for name in ("roc_auc", "average_precision"):
            add(name, None, None, reason=HARD_REASON)
        for name in ("brier", "log_loss"):
            add(name, None, None, reason=HARD_REASON, unit="unitless", direction="lower")
        return counts, out, Curves(roc=(), pr=(), reason=HARD_REASON)

    prob = np.asarray(scores, dtype=np.float64)
    if prepared is None or prob.shape != truth.shape:
        raise ValueError("probability metrics require aligned scores and prepared boundaries")
    add("brier", float(np.mean((prob - truth) ** 2)), unit="unitless", direction="lower")
    clipped = np.clip(prob, LOG_EPSILON, 1 - LOG_EPSILON)
    add(
        "log_loss",
        float(-np.where(truth, np.log(clipped), np.log1p(-clipped)).mean()),
        unit="unitless",
        direction="lower",
    )
    neg = n - pos
    if not pos or not neg:
        for name in ("roc_auc", "average_precision"):
            add(name, None, None, reason=ONE_CLASS_REASON)
        return counts, out, Curves(roc=(), pr=(), reason=ONE_CLASS_REASON)

    cum_tp, cum_fp = prepared.tp, prepared.fp
    recall, fpr = cum_tp / pos, cum_fp / neg
    # Distinct descending score boundaries; trapezoids give half-credit to ties.
    auc = np.sum(np.diff(cum_fp) * ((cum_tp[:-1] + cum_tp[1:]) * 0.5)) / (pos * neg)
    precision = np.r_[1.0, cum_tp[1:] / prepared.alerts[1:]]
    ap = np.sum(np.diff(cum_tp) * precision[1:]) / pos
    add("roc_auc", float(auc), pos * neg)
    add("average_precision", float(ap), pos)
    return counts, out, Curves(roc=_plot(fpr, recall), pr=_plot(recall[::-1], precision[::-1]))
