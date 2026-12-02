# evalscope

Inspect held-out binary predictions, compare operating points, and trace a
verified weak slice back to its records. Live Mode uses a loopback server;
the same charts also work in a standalone HTML snapshot.

## Run the demos from this checkout

```sh
uv sync --group dev --extra pandas
npm --prefix frontend ci
npm --prefix frontend run build
uv run evalscope demo
```

**Credit showdown** compares three models on 20,000 decisions. Open Model
comparison and choose **Only A right** to inspect regressions. Compare
Discovery and Verification for new customers in the west before drawing a
conclusion from the overall ranking.

For the rare-event example, run `uv run evalscope demo --preset imbalanced-fraud`.
Select a **Top-2%** operating point and inspect its 500 alerts; equal scores at
the cutoff do not increase capacity. `uv run evalscope open` opens Setup for
your own table or either preset.

With default samples, the self-contained credit snapshot is 1,503,583 bytes
on disk (404,629 gzip); fraud is 1,173,641 bytes (319,041 gzip).

## Evaluate without starting a server

```python
import polars as pl
from evalscope import evaluate

report = evaluate(
    pl.DataFrame({"actual": [0, 1, 0, 1], "score": [0.1, 0.8, 0.7, 0.6]}),
    y_true="actual",
    models={"baseline": "score"},
)
print(report.to_markdown())
report.to_html("evaluation.html")
```

`uv run evalscope schema` prints the versioned public report's JSON Schema.
Set `EvalConfig(no_samples=True)` or pass `--no-samples` to `evalscope report`
when sharing aggregates without raw example rows. See [Methodology](METHODOLOGY.md)
for interval definitions, holdout safeguards and the privacy boundary.
