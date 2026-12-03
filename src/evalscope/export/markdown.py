"""Render the public report as a standalone, aggregate-only Markdown summary."""

from __future__ import annotations

import re
from html import escape

from ..models import (
    EvaluationReport,
    MetricEstimate,
    OperatingPoint,
    PairedComparison,
    SliceResult,
)
from ..predicates import predicate_label

_MARKUP = re.compile(r"([\\`*_{}\[\]()#!|])")
_BLOCK = re.compile(r"^(?:[-+]|[0-9]+[.)])(?=\s|$)")
_NAMES = {
    "accuracy": "Accuracy",
    "alert_rate": "Alert rate",
    "average_precision": "Average precision",
    "brier": "Brier score",
    "ece": "Expected calibration error (ECE)",
    "expected_cost": "Expected cost per row",
    "expected_payoff": "Expected payoff per row",
    "f1": "F1",
    "fnr": "False negative rate",
    "fpr": "False positive rate",
    "log_loss": "Log loss",
    "model_b_regression": "Model B regression",
    "overall_error": "Overall error",
    "roc_auc": "ROC AUC",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "bias": "Mean residual (prediction - truth)",
    "median_abs_error": "Median absolute error",
    "abs_error": "Absolute error",
    "sq_error": "Squared error",
    "signed_residual": "Signed residual",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1",
    "micro_precision": "Micro precision",
    "micro_recall": "Micro recall",
    "micro_f1": "Micro F1",
    "top_1_class_accuracy": "Top-1 class accuracy",
    "top_2_class_accuracy": "Top-2 class accuracy",
    "top_3_class_accuracy": "Top-3 class accuracy",
    "top_4_class_accuracy": "Top-4 class accuracy",
    "top_5_class_accuracy": "Top-5 class accuracy",
    "class_error": "Class error",
}
_POINT_PROVENANCE = {
    "fixed": "Fixed",
    "user_selected": "User-selected",
    "full_data_solved": "Tuned on the full evaluation population",
    "discovery_solved": "Tuned on Discovery only",
}
_SLICE_HIGHLIGHTS = 8


def _text(value: str) -> str:
    """Make untrusted text safe even when used in headings or table cells."""
    flattened = " ".join(value.splitlines()).strip()
    escaped = _MARKUP.sub(r"\\\1", escape(flattened, quote=False))
    return _BLOCK.sub(lambda match: match[0][:-1] + "\\" + match[0][-1], escaped)


def _name(value: str) -> str:
    return _NAMES.get(value, _text(value.replace("_", " ").capitalize()))


def _number(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "0"
    return format(value, "+.6g" if signed else ".6g")


def _estimate(estimate: MetricEstimate | None, *, signed: bool = False) -> str:
    if estimate is None:
        return "Unavailable"
    if estimate.value is None:
        detail = f" — {_text(estimate.reason)}" if estimate.reason else ""
        return f"Unavailable{detail}"
    return _number(estimate.value, signed=signed)


def _interval(estimate: MetricEstimate | None) -> str:
    if estimate is None or estimate.interval is None:
        return (
            _text(estimate.uncertainty_reason.replace("_", " "))
            if estimate is not None and estimate.uncertainty_reason and estimate.value is not None
            else "—"
        )
    ci = estimate.interval
    return (
        f"{ci.level:.1%} [{_number(ci.lower)}, {_number(ci.upper)}]"
        f" ({_text(ci.method.replace('_', ' '))})"
    )


def _policy(point: OperatingPoint) -> str:
    if point.method == "threshold":
        return f"Alert at p ≥ {point.threshold}"
    if point.method == "all_negative":
        return "Never alert"
    if point.method == "hard_label":
        return "Supplied hard labels"
    settings = (
        f"Top-K: {point.capacity_rows:,} alerts"
        if point.capacity_rows is not None
        else ("Top-K alerts")
    )
    if point.capacity_percent is not None:
        settings += f" ({point.capacity_percent}% capacity)"
    if point.cutoff is not None:
        settings += f"; cutoff {point.cutoff} with stable base-order tie-break"
    return settings


def _direction(estimate: MetricEstimate) -> str:
    if estimate.direction == "higher":
        return "Higher is better"
    if estimate.direction == "lower":
        return "Lower is better"
    return "Neither"


def _significance(estimate: MetricEstimate) -> str:
    if estimate.value is None:
        return "Unavailable"
    interval, p = estimate.interval, estimate.p_value
    if interval is None or p is None:
        return "Paired inference unavailable"
    if interval.lower <= 0 <= interval.upper or p >= 1.0 - interval.level:
        return "Not significant"
    if estimate.direction == "neither":
        return "Significant difference"
    better = (interval.lower > 0) == (estimate.direction == "higher")
    return "Significant improvement" if better else "Significant regression"


def _pair(lines: list[str], pair: PairedComparison) -> None:
    lines.extend(
        ("", f"### {_text(pair.model_a)} → {_text(pair.model_b)}", "", "Deltas are B minus A.", "")
    )
    if pair.reason:
        lines.extend((_text(pair.reason), ""))
    if pair.quadrants is not None:
        q = pair.quadrants
        lines.extend(
            (
                f"Both right: {q['both_right']:,}; only A right: {q['only_a_right']:,}; "
                f"only B right: {q['only_b_right']:,}; both wrong: {q['both_wrong']:,}.",
                "",
            )
        )
    if pair.mcnemar is not None:
        test = pair.mcnemar
        lines.extend(
            (
                f"McNemar ({_text(test.method.replace('_', ' '))}): "
                f"p = {_number(test.p_value)}; {test.discordant:,} discordant rows.",
                "",
            )
        )
        if test.note:
            lines.extend((_text(test.note), ""))
    if pair.deltas:
        lines.extend(
            (
                "| Metric | Delta | Paired interval | p | Direction | Interpretation |",
                "| --- | ---: | --- | ---: | --- | --- |",
            )
        )
        for metric, estimate in pair.deltas.items():
            lines.append(
                f"| {_name(metric)} | {_estimate(estimate, signed=True)} "
                f"| {_interval(estimate)} | {_number(estimate.p_value)} "
                f"| {_direction(estimate)} | {_significance(estimate)} |"
            )


def _slices(lines: list[str], results: tuple[SliceResult, ...]) -> None:
    verified = [item for item in results if item.status == "verified"]
    exploratory = [item for item in results if item.status != "verified"]
    for title, items in (("Verified", verified), ("Exploratory / Unconfirmed", exploratory)):
        lines.extend(("", f"#### {title} ({len(items):,})"))
        for s in items[:_SLICE_HIGHLIGHTS]:
            label = s.label
            if not label and s.predicate is not None:
                label = predicate_label(s.predicate)
            w_disc = (
                f" (w={_number(s.weighted_discovery_support)})"
                if s.weighted_discovery_support is not None
                else ""
            )
            w_ver = f" (w={_number(s.weighted_support)})" if s.weighted_support is not None else ""
            lines.append(
                f"- **{_text(label) or 'Rule unavailable'}**"
                f" — Discovery: n = {s.discovery_support:,}{w_disc}, "
                f"lift {_number(s.discovery_lift, signed=True)}; "
                f"Verification: n = {s.verification_support:,}{w_ver}, "
                f"lift {_estimate(s.lift, signed=True)} ({_interval(s.lift)}); "
                f"p = {_number(s.p_value)}, q = {_number(s.q_value)}."
            )
            if s.calibration_bias is not None:
                lines.append(
                    f"  Signed calibration bias: {_number(s.calibration_bias, signed=True)}."
                )
            if s.reasons:
                reason = "; ".join(r.replace("_", " ") for r in s.reasons)
                lines.append(f"  {_text(reason)}.")
        if len(items) > _SLICE_HIGHLIGHTS:
            lines.append(f"- {len(items) - _SLICE_HIGHLIGHTS:,} more in the public JSON or HTML.")


def render_markdown(report: EvaluationReport) -> str:
    """A Markdown summary from the same estimates as JSON/HTML, never sample rows."""
    metadata = report.metadata
    pop_line = f"**Population:** {metadata.row_count:,} rows; {metadata.feature_count:,} features"
    if metadata.task != "binary":
        pop_line += f"; task: {metadata.task}"
    if metadata.weight_col is not None:
        pop_line += f"; weight column: {_text(metadata.weight_col)}"
    pop_line += "."
    lines = [
        "# Evaluation report",
        "",
        f"**Dataset:** {_text(metadata.display_name)}",
        "",
        pop_line,
        "",
        f"**Prediction provenance:** {_text(metadata.provenance_note)}",
    ]
    if (badge := metadata.upstream) is not None:
        lines.extend(("", f"**Upstream split audit:** {_text(badge.status.capitalize())}."))
        if badge.reason:
            lines.append(f"- {_text(badge.reason)}")
        if badge.counts:
            badge_counts = ", ".join(
                f"{_text(key.replace('_', ' '))}: {value:,}"
                for key, value in sorted(badge.counts.items())
            )
            lines.append(f"- {badge_counts}")
    lines.extend(f"- {_text(note)}" for note in metadata.warnings)
    if (state := report.captured_state) is not None:
        lines.extend(
            (
                "",
                "## Captured cohort",
                "",
                f"View: {_text(state.active_view)}; lens: {_name(state.lens)}.",
            )
        )
        if state.active_model is not None:
            lines.append(f"Active model: {_text(state.active_model)}.")
        if state.pair is not None:
            lines.append(f"Ordered pair: {_text(state.pair[0])} → {_text(state.pair[1])}.")
        if state.matched is not None:
            lines.append(f"Captured matches: {state.matched:,} of {metadata.row_count:,} rows.")
        filter_count = len(state.filters) or int(state.filter is not None)
        lines.append(f"Filters: {filter_count:,}; filter values are omitted from Markdown.")
        if state.sort_by is not None:
            order = "descending" if state.descending else "ascending"
            lines.append(f"Captured sort: {_text(state.sort_by)} ({order}).")
        if state.retuned:
            lines.append("The settings were retuned after viewing Verification.")
    if report.privacy.redacted:
        lines.extend(("", "Row samples and score scatter were redacted from the report."))
    lines.extend(("", "Markdown contains no row samples or row-level scatter."))
    if metadata.task == "binary" and report.confusions:
        lines.extend(
            (
                "",
                "## Operating points",
                "",
                "| Model | Policy | Selection | Objective | FP | FN | TP | TN |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            )
        )
        for name in metadata.model_names:
            point = report.operating_points[name]
            cost = point.costs
            lines.append(
                f"| {_text(name)} | {_policy(point)} | {_POINT_PROVENANCE[point.provenance]} "
                f"| {'Maximize payoff' if point.objective == 'payoff' else 'Minimize cost'} "
                f"| {_number(cost.fp)} | {_number(cost.fn)} "
                f"| {_number(cost.tp)} | {_number(cost.tn)} |"
            )
        lines.extend(
            (
                "",
                "## Confusion counts",
                "",
                "| Model | TP | FP | FN | TN |",
                "| --- | ---: | ---: | ---: | ---: |",
            )
        )
        for name in metadata.model_names:
            counts = report.confusions[name]
            lines.append(
                f"| {_text(name)} | {counts['TP']:,} | {counts['FP']:,} "
                f"| {counts['FN']:,} | {counts['TN']:,} |"
            )
    if metadata.task == "multiclass" and report.multiclass_confusions:
        lines.extend(("", "## Multiclass confusion matrices"))
        for name in metadata.model_names:
            mc = report.multiclass_confusions[name]
            header = "| True \\ Pred | " + " | ".join(_text(str(lbl)) for lbl in mc.labels) + " |"
            sep = "| --- | " + " | ".join("---:" for _ in mc.labels) + " |"
            lines.extend(("", f"### {_text(name)}", "", header, sep))
            for lbl, row_counts in zip(mc.labels, mc.counts, strict=True):
                cells = " | ".join(f"{c:,}" for c in row_counts)
                lines.append(f"| {_text(str(lbl))} | {cells} |")
        if report.per_class:
            lines.extend(
                (
                    "",
                    "## Per-class OvR metrics",
                    "",
                    "| Model | Class | Support | Precision | Recall | F1 "
                    "| ROC AUC | Average precision |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                )
            )
            for name in metadata.model_names:
                for pc in report.per_class.get(name, ()):
                    lines.append(
                        f"| {_text(name)} | {_text(str(pc.label))} | {pc.support:,} "
                        f"| {_estimate(pc.metrics.get('precision'))} "
                        f"| {_estimate(pc.metrics.get('recall'))} "
                        f"| {_estimate(pc.metrics.get('f1'))} "
                        f"| {_estimate(pc.metrics.get('roc_auc'))} "
                        f"| {_estimate(pc.metrics.get('average_precision'))} |"
                    )
    lines.extend(
        (
            "",
            "## Leaderboard",
            "",
            (
                "Residual = prediction - truth. Bootstrap intervals resample unweighted units and "
                "apply observation weights inside each replicate."
                if metadata.task == "regression"
                else "Rates are shown as fractions. Bootstrap intervals are conditional on the "
                "listed operating points; they do not correct for tuning on the same outcomes."
            ),
            "",
            "| Model | Metric | Estimate | Interval | Direction |",
            "| --- | --- | ---: | --- | --- |",
        )
    )
    for name in metadata.model_names:
        for metric, estimate in report.leaderboard.get(name, {}).items():
            lines.append(
                f"| {_text(name)} | {_name(metric)} | {_estimate(estimate)} "
                f"| {_interval(estimate)} | {_direction(estimate)} |"
            )

    lines.extend(("", "## Paired comparisons"))
    if report.comparison_reason:
        lines.extend(("", _text(report.comparison_reason)))
    for pair in report.comparisons:
        _pair(lines, pair)

    lines.extend(("", "## Weak slices"))
    if not report.slice_runs and not report.slices:
        lines.extend(("", "No slice results were captured."))
    elif not report.slice_runs:
        _slices(lines, report.slices)
    for run in report.slice_runs:
        title = _text(run.model) if run.pair is None else " → ".join(map(_text, run.pair))
        lines.extend(
            (
                "",
                f"### {title}: {_name(run.lens)}",
                "",
                f"Discovery: {run.discovery_eligible:,} eligible / {run.discovery_rows:,} rows; "
                f"Verification: {run.verification_eligible:,} eligible / {run.verification_rows:,} "
                f"rows. {run.family_size:,} frozen candidates.",
            )
        )
        if run.discovery_groups is not None and run.verification_groups is not None:
            lines.append(
                f"Groups: {run.discovery_groups:,} Discovery, "
                f"{run.verification_groups:,} Verification."
            )
        if run.reason:
            lines.append(_text(run.reason))
        lines.extend(f"- {_text(note)}" for note in run.notes)
        _slices(lines, run.results)
    return "\n".join(lines).rstrip() + "\n"
