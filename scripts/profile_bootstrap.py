"""Time the exact paired bootstrap, independent of IO, UI and report rendering."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl

from evalscope.config import EvalConfig
from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.metrics.bootstrap import bootstrap_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument(
        "--groups", type=int, default=4_000, help="Zero selects stratified row bootstrap"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    a, b = rng.random((2, args.rows))
    frame = pl.DataFrame({"y": rng.random(args.rows) < (a + b) / 2, "a": a, "b": b})
    if args.groups:
        frame = frame.with_columns(pl.Series("entity", rng.integers(args.groups, size=args.rows)))
    started = perf_counter()
    dataset = load_dataset(
        frame, y_true="y", models={"A": "a", "B": "b"}, group_col="entity" if args.groups else None
    )
    context = prepare_context(dataset, EvalConfig(seed=args.seed, bootstrap_rounds=args.rounds))
    ordered = perf_counter()
    draws = bootstrap_metrics(context)
    finished = perf_counter()
    print(
        json.dumps(
            {
                **vars(args),
                "load_and_sort_seconds": ordered - started,
                "bootstrap_seconds": finished - ordered,
                "valid_paired_auc_draws": int(
                    np.isfinite(draws["B"]["roc_auc"] - draws["A"]["roc_auc"]).sum()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
