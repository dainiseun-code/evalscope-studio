import io

import polars as pl
from fastapi.testclient import TestClient

from evalscope.evaluation import prepare_context
from evalscope.loader import load_dataset
from evalscope.server.app import create_app
from evalscope.server.explorer import query_rows
from evalscope.server.session import DatasetSession


def test_disagreement_selects_incorrect_model_and_separates_explicit_sort_cache():
    f = pl.DataFrame({"id": [0, 1, 2], "y": [0, 0, 1], "a": [0.1, 0.1, 0.9], "b": [0.6, 0.95, 0.9]})
    session = DatasetSession(load_dataset(f, y_true="y", models={"A": "a", "B": "b"}, id_col="id"))
    with TestClient(create_app(session, token="t"), base_url="http://localhost:8421") as client:
        query = {
            "dataset_version": session.dataset_version,
            "filters": [{"kind": "disagreement", "a": "A", "b": "B", "quadrant": "only_a_right"}],
        }
        for override, expected in [(None, [1, 0]), ("A", [0, 1]), (None, [1, 0])]:
            body = query if override is None else {**query, "model": override}
            page = client.post("/api/rows", json=body).json()
            assert [record["id"] for record in page["rows"]] == expected
            downloaded = client.post(
                "/api/export/rows",
                headers={"X-EvalScope-Token": "t"},
                json={**body, "format": "parquet"},
            )
            assert pl.read_parquet(io.BytesIO(downloaded.content))["id"].to_list() == expected


def test_arrow_nan_sort_uses_original_ordinal_for_all_missing_values():
    f = pl.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "y": [0, 1, 0, 1],
            "p": [0.1, 0.7, 0.6, 0.9],
            "x": [None, float("nan"), 2.0, 1.0],
        }
    )
    ctx = prepare_context(load_dataset(f, y_true="y", models={"A": "p"}, id_col="id"))
    page = query_rows(ctx, sort_by="x")
    scope = {"df": f.to_pandas(use_pyarrow_extension_array=True)}
    exec(page.pandas_code, scope)
    assert scope["result"]["id"].tolist() == [r["id"] for r in page.rows] == [3, 2, 0, 1]
