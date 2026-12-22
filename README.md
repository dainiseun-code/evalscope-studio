# evalscope-studio (`evalscope`)

Local ML error analysis and model comparison studio. Inspect held-out predictions, compare operating points, and trace verified weak slices back to exact records—both in a loopback Live Studio and in a self-contained single-file HTML snapshot.

> [!IMPORTANT]
> Install **`evalscope-studio`** from this repository's GitHub Releases (not PyPI). PyPI hosts an unrelated `evalscope` LLM benchmarking package that collides with this package's `evalscope` Python module and `evalscope` CLI name.

![EvalScope credit-showdown workflow](docs/demo.svg)

## Quick start (zero-Node wheel/CLI)

```sh
uvx --from https://github.com/dainiseun-code/evalscope-studio/releases/download/v2.0.0/evalscope_studio-2.0.0-py3-none-any.whl evalscope-studio demo
# or:
pip install https://github.com/dainiseun-code/evalscope-studio/releases/download/v2.0.0/evalscope_studio-2.0.0-py3-none-any.whl
evalscope-studio demo
```

To install from a source checkout instead of a GitHub Release wheel, build the frontend first (see [Development from source](#development-from-source)); `src/evalscope/static/` is not committed to Git.

**Credit showdown** (`credit-showdown`, 20,000 credit decisions across 4,000 customers) shows `gbdt_v1` winning global ROC-AUC (`0.8753` vs `baseline_lr` `0.7982`) while masking miscalibration (`ECE 0.0703` vs `0.0026`), late-period decay, and a verified blind spot for `region = 'west' AND tenure_months <= 2.5` (FNR lift `+0.4364`, BH `q = 0.0031`). Open **Model comparison**, click **Only A right** (`1,404` regressions), drill into the verified weak slice, and copy the exact Polars/pandas filter.

For the rare-event capacity story (`25,000` transactions, ~1.5% positives with tied scores at the cutoff):

```sh
evalscope-studio demo --preset imbalanced-fraud
```

Select a **Top-2%** operating point to inspect the exact **500 alerts** selected by score and base-row ordinal tie-breaking. To start from Setup on your own CSV/Parquet files, run `evalscope-studio open`.

With default settings (`200` embedded sample rows), the standalone offline HTML snapshots measure:
- `credit-showdown`: **1,503,583 bytes** raw (**404,629 bytes** gzip level 6)
- `imbalanced-fraud`: **1,173,641 bytes** raw (**319,041 bytes** gzip level 6)

## Offline / headless evaluation (no browser or server)

### CLI

```sh
evalscope-studio report preds.csv \
  --y-true y \
  --id-col id \
  --model baseline=A \
  --model candidate=B \
  --html report.html \
  --json report.json \
  --markdown leaderboard.md
```

Pass `--no-samples` to strip all raw example rows and individual score scatter points from both JSON and HTML outputs while preserving aggregate summaries, 2D score histograms, and verified slice statistics. Pass `--task regression` for continuous targets (`residual = prediction - truth`), `--task multiclass --class-label a,b,c --model m=pa,pb,pc` for multiclass classification (`K×K` confusion drilldown, OvR metrics, top-k class accuracy, confidence & OvR calibration), and `--weight-col WEIGHT` for sample-weighted evaluation. Run `evalscope-studio schema` to print the versioned JSON Schema of `EvaluationReport`.

### Python API

```python
import polars as pl
from evalscope import evaluate

report = evaluate(
    pl.DataFrame({"actual": [0, 1, 0, 1], "a": [0.1, 0.8, 0.7, 0.6], "b": [0.2, 0.9, 0.3, 0.7]}),
    y_true="actual",
    models={"baseline": "a", "candidate": "b"},
)
pair = report.compare("baseline", "candidate")
print(report.to_markdown())
report.to_html("evaluation.html")
report.to_json("evaluation.json")
```

## Companion workflow with `splitlint`

Use [`splitlint`](https://github.com/dainiseun-code/splitlint) to audit dataset splits before training, then pass the saved audit JSON into `evalscope-studio` when evaluating held-out predictions later:

```sh
splitlint audit data.parquet --split-col split --json audit.json
evalscope-studio open preds.parquet --y-true y --model baseline=p --splitlint-report audit.json
```

> [!NOTE]
> These two files represent **pre-training data** (`data.parquet`) and **held-out predictions produced later** (`preds.parquet`). Displaying the `splitlint` badge preserves provenance context, not proof that `preds.parquet` was strictly held out.

## Development from source

```sh
uv sync --group dev --extra pandas
npm --prefix frontend ci
npm --prefix frontend run typecheck
npm --prefix frontend run test:unit
npm --prefix frontend run build
uv run ruff check .
uv run ruff format --check .
uv run mypy src/evalscope
uv run pytest --cov=evalscope
uv build
```

See [Methodology](METHODOLOGY.md) for interval definitions, holdout verification, privacy redaction rules, and scale benchmark measurements.
