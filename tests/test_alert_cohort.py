from __future__ import annotations

import numpy as np
import polars as pl

from evalscope import EvalConfig, evaluate
from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.thresholds import solve
from evalscope.models import DecisionFilter
from evalscope.server.explorer import filtered_frame


def test_redacted_capacity_cohort_retains_exact_alert_count_no_members():
    f = pl.DataFrame({"id": np.arange(4), "y": [1, 0, 1, 0], "p": [0.9, 0.7, 0.7, 0.1]})
    options = {"y_true": "y", "id_col": "id", "models": {"R": "p"}}
    ds = load_dataset(f, **options)
    ctx = prepare_context(ds)
    point = solve("R", ctx.prepared["R"], "top_k", capacity_percent=50).point
    assert point
    points = {"R": point}
    ctx = prepare_context(ds, operating_points=points)
    alerts = DecisionFilter(model="R", positive=True)
    assert sorted(filtered_frame(ctx, [alerts])["id"].to_list()) == [0, 1]
    report = evaluate(f, **options, operating_points=points, config=EvalConfig(no_samples=True))
    cohort = next(c for c in report.cohorts if c.filters == (alerts,))
    assert cohort.total == 2 and not cohort.sample_indices and not report.sample_rows
