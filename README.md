# evalscope

Local model comparison for held-out predictions. The initial scaffold evaluates
binary classifiers and exports aggregate confusion counts without embedding
the source table.

```python
import polars as pl
from evalscope import evaluate

report = evaluate(
    pl.DataFrame({"actual": [0, 1, 0, 1], "score": [0.1, 0.8, 0.7, 0.6]}),
    y_true="actual",
    models={"baseline": "score"},
)
print(report.to_markdown())
```

`uv run evalscope schema` prints the versioned public report's JSON Schema.
