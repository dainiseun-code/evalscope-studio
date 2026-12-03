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
    weights: ArrayLike | None = None,
) -> tuple[ConfusionCounts, dict[str, MetricEstimate], Curves]:
    truth = np.asarray(y, dtype=np.bool_)
    pred = np.asarray(mask, dtype=np.bool_)
    if truth.ndim != 1 or pred.shape != truth.shape or not truth.size:
        raise ValueError("expected nonempty aligned truth and decision vectors")
    n = truth.size
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.shape != truth.shape or np.any(w < 0) or float(np.sum(w)) <= 0):
        raise ValueError("weights must align with truth and have positive total")

    pos = int(np.count_nonzero(truth))
    alerts = int(np.count_nonzero(pred))
    tp = int(np.count_nonzero(pred & truth))
    fp, fn = alerts - tp, pos - tp
    tn = n - pos - fp
    counts = ConfusionCounts(TP=tp, FP=fp, FN=fn, TN=tn)

    if w is None:
        w_n: float | None = None
        w_tp = float(tp)
        w_fp = float(fp)
        w_fn = float(fn)
        w_tn = float(tn)
        w_pos = float(pos)
        w_neg = float(n - pos)
        w_alerts = float(alerts)
        w_total = float(n)
    else:
        w_tp = float(np.sum(w[pred & truth]))
        w_fp = float(np.sum(w[pred & ~truth]))
        w_fn = float(np.sum(w[~pred & truth]))
        w_tn = float(np.sum(w[~pred & ~truth]))
        w_pos = w_tp + w_fn
        w_neg = w_tn + w_fp
        w_alerts = w_tp + w_fp
        w_total = w_pos + w_neg
        w_n = w_total

    out: dict[str, MetricEstimate] = {}

    def add(
        name: str,
        value: float | None,
        denominator: int | None = n,
        weighted_denominator: float | None = w_n,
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
            weighted_support=w_n,
            weighted_denominator=weighted_denominator,
            direction=direction,
            unit=unit,
            reason=reason,
        )

    for name, num, den, w_den in (
        ("accuracy", w_tp + w_tn, n, w_n),
        ("precision", w_tp, alerts, w_alerts if w is not None else None),
        ("recall", w_tp, pos, w_pos if w is not None else None),
        ("specificity", w_tn, n - pos, w_neg if w is not None else None),
        ("f1", 2 * w_tp, alerts + pos, (w_alerts + w_pos) if w is not None else None),
    ):
        eff_den = w_den if w_den is not None else float(den)
        add(
            name,
            num / eff_den if eff_den > 0.0 else None,
            den,
            w_den,
            reason=None if eff_den > 0.0 else "Zero denominator.",
        )
    add("alert_rate", w_alerts / w_total, direction="neither")
    add(
        "expected_cost" if objective == "cost" else "expected_payoff",
        (w_tp * costs.tp + w_fp * costs.fp + w_fn * costs.fn + w_tn * costs.tn) / w_total,
        direction="lower" if objective == "cost" else "higher",
        unit="cost_per_row",
    )
    if kind == "hard":
        for name in ("roc_auc", "average_precision"):
            add(name, None, None, None, reason=HARD_REASON)
        for name in ("brier", "log_loss"):
            add(name, None, None, None, reason=HARD_REASON, unit="unitless", direction="lower")
        return counts, out, Curves(roc=(), pr=(), reason=HARD_REASON)

    prob = np.asarray(scores, dtype=np.float64)
    if prepared is None or prob.shape != truth.shape:
        raise ValueError("probability metrics require aligned scores and prepared boundaries")
    sq_err = (prob - truth) ** 2
    clipped = np.clip(prob, LOG_EPSILON, 1 - LOG_EPSILON)
    log_l = -np.where(truth, np.log(clipped), np.log1p(-clipped))
    if w is None:
        add("brier", float(np.mean(sq_err)), unit="unitless", direction="lower")
        add("log_loss", float(np.mean(log_l)), unit="unitless", direction="lower")
    else:
        add("brier", float(np.sum(w * sq_err) / w_total), unit="unitless", direction="lower")
        add("log_loss", float(np.sum(w * log_l) / w_total), unit="unitless", direction="lower")

    neg = n - pos
    if not pos or not neg or w_pos <= 0.0 or w_neg <= 0.0:
        for name in ("roc_auc", "average_precision"):
            add(name, None, None, None, reason=ONE_CLASS_REASON)
        return counts, out, Curves(roc=(), pr=(), reason=ONE_CLASS_REASON)

    if w is None:
        cum_tp = prepared.tp.astype(np.float64)
        cum_fp = prepared.fp.astype(np.float64)
        cum_alerts = prepared.alerts.astype(np.float64)
    else:
        assert (
            prepared.w_tp is not None
            and prepared.w_fp is not None
            and prepared.w_alerts is not None
        )
        cum_tp = prepared.w_tp
        cum_fp = prepared.w_fp
        cum_alerts = prepared.w_alerts

    recall, fpr = cum_tp / w_pos, cum_fp / w_neg
    # Distinct descending score boundaries; trapezoids give half-credit to ties.
    auc = np.sum(np.diff(cum_fp) * ((cum_tp[:-1] + cum_tp[1:]) * 0.5)) / (w_pos * w_neg)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec_tail = np.where(cum_alerts[1:] > 0, cum_tp[1:] / cum_alerts[1:], 1.0)
    precision = np.r_[1.0, prec_tail]
    ap = np.sum(np.diff(cum_tp) * precision[1:]) / w_pos
    add("roc_auc", float(auc), pos * neg, w_pos * w_neg if w is not None else None)
    add("average_precision", float(ap), pos, w_pos if w is not None else None)
    return counts, out, Curves(roc=_plot(fpr, recall), pr=_plot(recall[::-1], precision[::-1]))
