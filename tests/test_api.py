"""E6 HTTP contracts over the real session and analysis services."""

import csv
import json
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier, Event

import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sklearn.model_selection import StratifiedShuffleSplit

from evalscope.config import Costs
from evalscope.metrics.thresholds import default_point
from evalscope.server import routes
from evalscope.server.app import create_app

BASE = "http://127.0.0.1:8421"
TOKEN = "X-EvalScope-Token"
DISAGREEMENT = {"kind": "disagreement", "a": "A", "b": "B", "quadrant": "only_a_right"}
FN = {"kind": "confusion", "model": "A", "cell": "FN"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(port=8421), base_url=BASE) as http:
        yield http


def _auth(client: TestClient) -> dict[str, str]:
    return {TOKEN: client.app.state.launch_token}


def _response(response: Response, status: int = 200) -> Response:
    assert response.status_code == status, response.text
    return response


def _load(client: TestClient, path: Path, **options: object) -> str:
    args = {"path": str(path), "y_true": "y", "models": {"A": "A", "B": "B"}, "id_col": "id"}
    args.update(options)
    loaded = _response(client.post("/api/dataset/load", json=args, headers=_auth(client))).json()
    version = loaded["dataset_version"]
    assert version
    return version


def _post(client: TestClient, path: str, version: str, **fields: object) -> Response:
    return client.post(
        path,
        json={"dataset_version": version, **fields},
        headers=_auth(client),
    )


@pytest.fixture
def oracle_path(six_row_oracle: pl.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "predictions.csv"
    six_row_oracle.with_columns(
        pl.Series("amount", [6, 2, 3, None, 5, 1]),
    ).write_csv(path)
    return path


def _ids(payload: dict) -> list[str]:
    return [row["id"] for row in payload["rows"]]


def _assert_code_ids(
    payload: dict,
    frame: pl.DataFrame,
    expected: list[str],
    pandas_frame: pd.DataFrame | None = None,
) -> None:
    pl_scope = {"df": frame}
    exec(payload["polars_code"], pl_scope)
    assert pl_scope["result"]["id"].to_list() == expected
    pdf = frame.to_pandas() if pandas_frame is None else pandas_frame.copy()
    pdf.index = range(40, 40 + len(pdf))  # ordinal ties must not depend on pandas index labels
    pd_scope = {"df": pdf}
    exec(payload["pandas_code"], pd_scope)
    assert pd_scope["result"]["id"].tolist() == expected


def _download_ids(
    response: Response,
    fmt: str,
    tmp_path: Path,
    *,
    name: str = "download",
) -> list[str]:
    _response(response)
    attachment = response.headers["content-disposition"].lower()
    assert "attachment" in attachment and f".{fmt}" in attachment
    path = tmp_path / f"{name}.{fmt}"
    path.write_bytes(response.content)
    frame = (
        pl.read_csv(path, schema_overrides={"id": pl.String})
        if fmt == "csv"
        else pl.read_parquet(path)
    )
    return frame["id"].to_list()


def test_setup_inspect_load_state_and_overview(client: TestClient, oracle_path: Path) -> None:
    setup = _response(client.get("/api/state")).json()
    assert setup["status"] == "setup"
    assert setup["dataset_version"] is None
    assert setup["metadata"] is None
    unloaded = client.post("/api/overview", json={"dataset_version": "not-loaded"})
    _response(unloaded, 409)

    inspect = _response(
        client.post(
            "/api/dataset/inspect",
            files={"file": ("oracle.csv", oracle_path.read_bytes(), "text/csv")},
            headers=_auth(client),
        )
    ).json()
    assert inspect["sample_rows"] == 6
    assert inspect["columns"] == ["id", "y", "A", "B", "amount"]
    assert {("id", "id"), ("y", "truth"), ("A", "prediction")} <= {
        (suggestion["column"], suggestion["role"]) for suggestion in inspect["suggestions"]
    }
    assert inspect["upload_handle"]
    assert _response(client.get("/api/state")).json() == setup

    load_args = {
        "upload_handle": inspect["upload_handle"],
        "y_true": "y",
        "models": {"A": "A", "B": "B"},
        "id_col": "id",
    }
    failed = client.post(
        "/api/dataset/load",
        headers=_auth(client),
        json=load_args | {"y_true": "not-the-target"},
    )
    _response(failed, 422)
    assert _response(client.get("/api/state")).json() == setup
    version = _response(
        client.post("/api/dataset/load", headers=_auth(client), json=load_args)
    ).json()["dataset_version"]
    loaded = _response(client.get("/api/state")).json()
    assert loaded["status"] == "loaded"
    assert loaded["dataset_version"] == version
    assert loaded["metadata"]["row_count"] == 6
    assert loaded["metadata"]["model_names"] == ["A", "B"]
    assert "held-out" in loaded["metadata"]["provenance_note"]
    assert loaded["capabilities"]["probability_models"] == ["A", "B"]
    preview = _response(
        client.post(
            "/api/dataset/inspect",
            json={"path": str(oracle_path)},
            headers=_auth(client),
        )
    ).json()
    assert preview["sample_rows"] == 6
    assert _response(client.get("/api/state")).json() == loaded

    report = _response(_post(client, "/api/overview", version)).json()
    assert report["dataset_version"] == version
    assert report["confusions"] == {
        "A": {"TP": 1, "FP": 1, "FN": 2, "TN": 2},
        "B": {"TP": 2, "FP": 1, "FN": 1, "TN": 2},
    }
    assert report["leaderboard"]["A"]["f1"]["value"] == pytest.approx(2 / 5)
    assert report["leaderboard"]["A"]["f1"]["interval"]["valid_draws"] == 500
    assert len(report["sweeps"]["A"]) == len(report["sweeps"]["B"]) == 101
    assert report["curves"]["A"]["roc"] and report["curves"]["A"]["pr"]


def test_solver_calibration_compare_and_slice_endpoints(
    client: TestClient, oracle_path: Path
) -> None:
    version = _load(client, oracle_path)
    solved = _response(
        _post(
            client,
            "/api/threshold/solve",
            version,
            model="A",
            method="top_k",
            capacity_percent=50,
        )
    ).json()
    assert solved["dataset_version"] == version
    assert solved["point"]["method"] == "capacity"
    assert solved["point"]["capacity_rows"] == solved["alert_count"] == 3
    assert solved["point"]["cutoff"] == 0.4
    assert solved["point"]["tie_ordinal"] == 1
    assert solved["achieved"] == 0.5

    reliability = _response(
        _post(
            client,
            "/api/calibration",
            version,
            model="A",
            strategy="uniform",
            bins=2,
        )
    ).json()
    assert reliability["dataset_version"] == version
    calibration = reliability["calibration"]
    assert [row["count"] for row in calibration["bins"]] == [4, 2]
    assert calibration["ece"] == pytest.approx(17 / 60)
    assert calibration["exact"]["brier"] == pytest.approx(1.75 / 6)
    assert calibration["binned"]["brier"] == pytest.approx(0.3325)
    assert reliability["trends"]["periods"] == [] and reliability["trends"]["reason"]

    paired = _response(_post(client, "/api/compare", version, a="A", b="B")).json()
    assert paired["dataset_version"] == version
    comparison = paired["comparison"]
    assert comparison["quadrants"] == {
        "only_a_right": 1,
        "only_b_right": 2,
        "both_right": 2,
        "both_wrong": 1,
    }
    assert comparison["deltas"]["f1"]["value"] == pytest.approx(4 / 15)
    assert comparison["mcnemar"]["p_value"] == 1
    assert sum(comparison["delta_histogram"]["counts"]) == 6
    assert paired["regression"]["lens"] == "model_b_regression"
    assert paired["regression"]["pair"] == ["A", "B"]

    slices = _response(
        _post(client, "/api/slices", version, model="A", lens="overall_error")
    ).json()
    assert slices["dataset_version"] == version
    run = slices["run"]
    assert run["lens"] == "overall_error" and run["model"] == "A"
    assert run["discovery_rows"] == run["verification_rows"] == 3
    assert run["reason"] and run["family_size"] == 0


def test_mixed_model_overview_does_not_hide_probability_curves(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
) -> None:
    path = tmp_path / "mix.parquet"
    pl.read_csv(oracle_path).with_columns((pl.col("B") >= 0.5).alias("hard")).write_parquet(path)
    version = _load(client, path, models={"A": "A", "B": "hard"})
    report = _response(_post(client, "/api/overview", version)).json()
    assert report["curves"]["A"]["roc"]
    assert not report["curves"]["B"]["roc"]
    assert report["curves"]["B"]["reason"]
    assert report["leaderboard"]["B"]["roc_auc"]["value"] is None
    assert report["leaderboard"]["B"]["f1"]["value"] == pytest.approx(2 / 3)
    result = _response(
        _post(client, "/api/threshold/solve", version, model="B", method="max_f1")
    ).json()
    assert result["point"] is None and result["reason"]


def test_rows_filter_code_ordered_downloads_and_chip_reset(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
) -> None:
    version = _load(client, oracle_path)
    payload = _response(
        _post(
            client,
            "/api/rows",
            version,
            filters=[DISAGREEMENT],
            page=1,
            page_size=20,
        )
    ).json()
    assert payload["dataset_version"] == version
    assert payload["page"] == 1 and payload["total"] == 1
    assert _ids(payload) == ["r5"]
    frame = pl.read_csv(oracle_path)
    _assert_code_ids(payload, frame, ["r5"])
    for fmt in ("csv", "parquet"):
        exported = _post(
            client,
            "/api/export/rows",
            version,
            filters=[DISAGREEMENT],
            page_size=1,
            format=fmt,
        )
        assert _download_ids(exported, fmt, tmp_path, name="r5") == ["r5"]

    fn = _response(_post(client, "/api/rows", version, filters=[FN])).json()
    assert fn["total"] == 2 and _ids(fn) == ["r3", "r2"]
    _assert_code_ids(fn, frame, ["r3", "r2"])
    predicate = {"column": "amount", "operator": "ge", "value": 3, "numeric": True}
    range_chip = {"kind": "feature", "predicate": predicate}
    narrowed = _response(_post(client, "/api/rows", version, filters=[FN, range_chip])).json()
    assert narrowed["total"] == 1 and _ids(narrowed) == ["r3"]
    _assert_code_ids(narrowed, frame, ["r3"])
    without_fn = _response(_post(client, "/api/rows", version, filters=[range_chip])).json()
    assert without_fn["total"] == 3 and set(_ids(without_fn)) == {"r1", "r3", "r5"}
    _assert_code_ids(without_fn, frame, _ids(without_fn))
    reset = _response(_post(client, "/api/rows", version, filters=[])).json()
    assert reset["total"] == 6
    for fmt in ("csv", "parquet"):
        exported = _post(
            client,
            "/api/export/rows",
            version,
            filters=[FN],
            page_size=1,
            format=fmt,
        )
        assert _download_ids(exported, fmt, tmp_path, name="fn") == ["r3", "r2"]


def test_pagination_and_distributions_use_full_selected_population(
    client: TestClient,
    oracle_path: Path,
) -> None:
    version = _load(client, oracle_path)
    first, second, past_end = [
        _response(_post(client, "/api/rows", version, page=i, page_size=1, filters=[FN])).json()
        for i in (1, 2, 3)
    ]
    assert [payload["total"] for payload in (first, second, past_end)] == [2, 2, 2]
    assert [_ids(payload) for payload in (first, second, past_end)] == [["r3"], ["r2"], []]
    assert first["distributions"] == second["distributions"] == past_end["distributions"]
    (distribution,) = first["distributions"]
    assert distribution["column"] == "amount"
    assert sum(row["overall"] for row in distribution["bins"]) == 6
    assert sum(row["selected"] for row in distribution["bins"]) == 2
    (missing,) = [b for b in distribution["bins"] if b["bucket"] == "missing"]
    assert missing["overall"] == 1 and missing["selected"] == 0

    pages = [
        _response(_post(client, "/api/rows", version, page=i, page_size=2)).json()
        for i in (1, 2, 3)
    ]
    ids = [row_id for payload in pages for row_id in _ids(payload)]
    assert sorted(ids) == ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert all(payload["total"] == 6 for payload in pages)


def test_top_k_ties_select_original_ordinals_and_keep_csv_quotes(
    client: TestClient,
    tmp_path: Path,
) -> None:
    column = 'notes "and quotes"'
    frame = pl.DataFrame(
        {
            "id": ["001", "1", "003", "4"],
            "y": [0, 0, 0, 1],
            "p": [0.9, 0.7, 0.7, 0.1],
            column: ['comma, and "double quote"', "line one\nline two", None, "spare"],
        }
    )
    path = tmp_path / "tied.parquet"
    frame.write_parquet(path)
    version = _load(client, path, models={"A": "p"})
    solution = _response(
        _post(
            client,
            "/api/threshold/solve",
            version,
            model="A",
            method="top_k",
            capacity_percent=50,
        )
    ).json()["point"]
    assert solution["cutoff"] == 0.7 and solution["tie_ordinal"] == 1
    args = {
        "points": {"A": solution},
        "filters": [{"kind": "confusion", "model": "A", "cell": "FP"}],
    }
    result = _response(_post(client, "/api/rows", version, **args)).json()
    assert result["total"] == 2 and _ids(result) == ["001", "1"]
    _assert_code_ids(result, frame, ["001", "1"])
    for fmt in ("csv", "parquet"):
        download = _post(client, "/api/export/rows", version, format=fmt, **args)
        assert _download_ids(download, fmt, tmp_path) == ["001", "1"]
        artifact = tmp_path / f"download.{fmt}"
        if fmt == "csv":
            # Polars retains doubled quotes in CSV header names. Use an independent
            # CSV reader to verify the actual artifact's header and escaped values.
            with artifact.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                assert reader.fieldnames == frame.columns
                actual = [row[column] for row in reader]
        else:
            local = pl.read_parquet(artifact)
            assert local.schema == frame.schema
            actual = local[column].to_list()
        assert actual == frame[column].head(2).to_list()


def test_joined_input_exports_and_codes_keep_distinct_leading_zero_ids(
    client: TestClient,
    tmp_path: Path,
) -> None:
    base, a, b = (tmp_path / name for name in ("base.csv", "a.csv", "b.csv"))
    base.write_text("id,y,amount\n001,0,7\n1,1,3\n010,0,5\n", encoding="utf-8")
    a.write_text("id,score\n1,.9\n010,.2\n001,.1\n", encoding="utf-8")
    b.write_text("id,score\n010,.3\n001,.8\n1,.6\n", encoding="utf-8")
    args = {
        "base": str(base),
        "y_true": "y",
        "id_col": "id",
        "model_files": {"A": f"{a}:score", "B": f"{b}:score"},
    }
    version = _response(client.post("/api/dataset/load", headers=_auth(client), json=args)).json()[
        "dataset_version"
    ]
    response = _response(_post(client, "/api/rows", version, filters=[DISAGREEMENT])).json()
    assert response["total"] == 1 and _ids(response) == ["001"]
    aligned = pl.DataFrame(
        {
            "id": ["001", "1", "010"],
            "y": [0, 1, 0],
            "amount": [7, 3, 5],
            "score": [0.1, 0.9, 0.2],
            "B": [0.8, 0.6, 0.3],
        }
    )
    _assert_code_ids(response, aligned, ["001"])
    for fmt in ("csv", "parquet"):
        response = _post(client, "/api/export/rows", version, filters=[DISAGREEMENT], format=fmt)
        assert _download_ids(response, fmt, tmp_path) == ["001"]


_CAT = 'category "and single quote\'"'
_NUM = 'numeric "value"'
_LITERAL = "say \"hello\", with 'quotes'"


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ({"column": _CAT, "operator": "ne_missing", "value": "X"}, ["r1", "r2", "r3", "r4"]),
        ({"column": _CAT, "operator": "is_not_null"}, ["r0", "r1", "r2", "r4"]),
        ({"column": _CAT, "operator": "is_null_or_in", "values": ["X", "Y"]}, ["r0", "r1", "r3"]),
        ({"column": _CAT, "operator": "eq", "value": _LITERAL}, ["r4"]),
        ({"column": _NUM, "operator": "f32_le", "value": 1.0, "impute": 2.0}, ["r0", "r1", "r4"]),
    ],
)
def test_predicate_download_and_both_snippets_agree_across_nullable_dtypes(
    client: TestClient,
    tmp_path: Path,
    predicate: dict,
    expected: list[str],
) -> None:
    frame = pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(5)],
            "y": [0, 1, 0, 1, 0],
            "p": [0.4, 0.6, 0.1, 0.9, 0.1],
            _CAT: ["X", "Y", "unseen in discovery", None, _LITERAL],
            _NUM: [0.0, 1.00000001, 2.0, None, 0.5],
        }
    )
    path = tmp_path / "features.parquet"
    frame.write_parquet(path)
    version = _load(client, path, models={"A": "p"})
    filters = [{"kind": "feature", "predicate": predicate}]
    result = _response(_post(client, "/api/rows", version, filters=filters, sort_by="id")).json()
    assert result["total"] == len(expected) and _ids(result) == expected
    for dtype in ("object", "string[pyarrow]", "category"):
        pdf = frame.to_pandas()
        pdf[_CAT] = pdf[_CAT].astype(dtype)
        _assert_code_ids(result, frame, expected, pdf)
    for fmt in ("csv", "parquet"):
        response = _post(
            client,
            "/api/export/rows",
            version,
            sort_by="id",
            filters=filters,
            format=fmt,
        )
        assert _download_ids(response, fmt, tmp_path) == expected


def test_verification_only_slice_codes_recreate_seeded_eligible_holdout(
    client: TestClient,
    tmp_path: Path,
) -> None:
    y = [0, 1] * 12
    ids = [f"r{i:02}" for i in range(len(y))]
    cohort = ["weak" if i % 3 else None for i in range(len(y))]
    frame = pl.DataFrame({"id": ids, "y": y, "p": [0.15, 0.85] * 12, "cohort": cohort})
    path = tmp_path / "holdout.parquet"
    frame.write_parquet(path)
    version = _load(client, path, models={"A": "p"})
    seed = 13
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    _, verification = next(splitter.split(y, y))
    expected = sorted(ids[i] for i in verification if y[i] == 1 and cohort[i] == "weak")
    filters = [
        {
            "kind": "slice",
            "population": "verification",
            "lens": "fnr",
            "seed": seed,
            "predicate": {"column": "cohort", "operator": "eq", "value": "weak"},
        }
    ]
    result = _response(_post(client, "/api/rows", version, sort_by="id", filters=filters)).json()
    assert expected and len(expected) < len(y) // 2
    assert result["total"] == len(expected) and _ids(result) == expected
    _assert_code_ids(result, frame, expected)
    for fmt in ("csv", "parquet"):
        response = _post(
            client,
            "/api/export/rows",
            version,
            sort_by="id",
            filters=filters,
            format=fmt,
        )
        assert _download_ids(response, fmt, tmp_path) == expected


@pytest.mark.parametrize(
    "fmt,mime",
    [
        ("html", "text/html"),
        ("json", "application/json"),
        ("markdown", "text/markdown"),
    ],
)
def test_snapshot_export_artifacts(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
    fmt: str,
    mime: str,
) -> None:
    version = _load(client, oracle_path)
    point = default_point("A", "prob", 0.85, Costs(fn=5)).model_dump(mode="json")
    artifact = _response(
        _post(
            client,
            "/api/export/snapshot",
            version,
            filters=[DISAGREEMENT],
            format=fmt,
            points={"A": point},
            active_view="explorer",
            no_samples=True,
        )
    )
    assert artifact.headers["content-type"].split(";")[0] == mime
    suffix = {"html": ".html", "markdown": ".md", "json": ".json"}[fmt]
    assert suffix in artifact.headers["content-disposition"]
    path = tmp_path / f"snapshot{suffix}"
    path.write_bytes(artifact.content)
    text = path.read_text(encoding="utf-8")
    assert text
    if fmt == "html":
        embedded = re.search(
            r'<script(?=[^>]*id="evalscope-snapshot")[^>]*>(.*?)</script>',
            text,
            re.S,
        )
        assert embedded
        report = json.loads(embedded[1])["report"]
    elif fmt == "markdown":
        assert "A" in text and "B" in text and "accuracy" in text.lower()
        return
    else:
        report = artifact.json()
    assert report["schema_version"] == "1.0"
    assert report["privacy"]["redacted"] is True and report["sample_rows"] == []
    assert report["operating_points"]["A"]["threshold"] == 0.85
    assert report["operating_points"]["A"]["costs"]["fn"] == 5
    assert report["captured_state"]["filters"] == [DISAGREEMENT]
    assert report["confusions"]["A"] == {"TP": 1, "FP": 0, "FN": 2, "TN": 3}
    assert report["captured_state"]["matched"] == 1
    assert report["captured_state"]["active_view"] == "explorer"
    assert report["comparisons"][0]["quadrants"] == {
        "both_right": 3,
        "both_wrong": 1,
        "only_a_right": 1,
        "only_b_right": 1,
    }


def test_snapshot_cache_separates_redacted_bytes_and_filter_state(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
) -> None:
    sentinel = "SENSITIVE_TEST_CATEGORY_BC5D8"
    extra = tmp_path / "private.parquet"
    pl.read_csv(oracle_path).with_columns(
        pl.Series("category", [sentinel] + ["public"] * 5),
    ).write_parquet(extra)
    version = _load(client, extra)
    filters = [
        {
            "kind": "feature",
            "predicate": {
                "column": "category",
                "operator": "eq",
                "value": sentinel,
            },
        }
    ]

    def fetch(*, redacted: bool, filters: list[dict]) -> Response:
        return _response(
            _post(
                client,
                "/api/export/snapshot",
                version,
                format="json",
                no_samples=redacted,
                max_sample_rows=6,
                filters=filters,
                bootstrap_rounds=50,
            )
        )

    with_sample = fetch(redacted=False, filters=filters)
    assert sentinel in with_sample.text
    assert with_sample.json()["captured_state"]["matched"] == 1
    redacted = fetch(redacted=True, filters=filters)
    assert sentinel not in redacted.text
    assert redacted.json()["captured_state"]["filters"] == [
        {"kind": "redacted", "label": "Filter redacted"}
    ]
    assert redacted.json()["captured_state"]["matched"] == 1
    assert redacted.json()["comparisons"][0]["scatter"] == []
    assert fetch(redacted=False, filters=filters).content == with_sample.content
    assert fetch(redacted=True, filters=filters).content == redacted.content
    reset = fetch(redacted=True, filters=[])
    assert reset.json()["captured_state"]["matched"] == 6
    assert reset.content != redacted.content


def test_invalid_inspects_loads_and_mappings_do_not_replace_live_dataset(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
) -> None:
    version = _load(client, oracle_path)
    original = _response(client.get("/api/state")).json()
    malformed = tmp_path / "malformed.csv"
    malformed.write_text('id,y,A\n"unterminated', encoding="utf-8")
    invalid = client.post(
        "/api/dataset/inspect",
        json={"path": str(malformed)},
        headers=_auth(client),
    )
    assert _response(invalid, 422).json()["detail"]

    late = tmp_path / "late.csv"
    late.write_text(
        "id,y,A\n" + "".join(f"id{i},{i % 2},0.2\n" for i in range(120)) + "bad,1,oops\n",
        encoding="utf-8",
    )
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("id,y,A\n001,0,.2\n001,1,.8\n", encoding="utf-8")
    incomplete = tmp_path / "incomplete-model.csv"
    incomplete.write_text("id,score\nr1,0.9\nr2,0.4\n", encoding="utf-8")
    requests = [
        {"path": str(late), "y_true": "y", "id_col": "id", "models": {"A": "A"}},
        {"path": str(duplicate), "y_true": "y", "id_col": "id", "models": {"A": "A"}},
        {"path": str(oracle_path), "y_true": "y", "id_col": "id", "models": {"A": "no-column"}},
        {
            "base": str(oracle_path),
            "y_true": "y",
            "id_col": "id",
            "model_files": {"A": f"{incomplete}:score"},
        },
    ]
    for args in requests:
        invalid = client.post("/api/dataset/load", headers=_auth(client), json=args)
        assert _response(invalid, 422).json()["detail"]
        assert _response(client.get("/api/state")).json() == original
        assert _ids(
            _response(_post(client, "/api/rows", version, filters=[DISAGREEMENT])).json()
        ) == [
            "r5",
        ]

    new_version = _load(client, oracle_path)
    assert new_version != version
    for endpoint, options in (
        ("/api/overview", {}),
        ("/api/threshold/solve", {"model": "A", "method": "max_f1"}),
        ("/api/calibration", {"model": "A"}),
        ("/api/compare", {"a": "A", "b": "B"}),
        ("/api/slices", {"model": "A"}),
        ("/api/rows", {}),
        ("/api/export/rows", {"format": "csv"}),
        ("/api/export/snapshot", {"format": "json"}),
    ):
        assert "refresh" in _response(_post(client, endpoint, version, **options), 409).text.lower()
    assert _response(client.get("/api/state")).json()["dataset_version"] == new_version


@pytest.mark.parametrize(
    "options",
    [
        {"page": 0},
        {"page_size": 0},
        {"page_size": 1001},
        {"page": "1"},
        {"model": "not-loaded"},
        {"sort_by": "bad-column"},
        {"filters": [{"kind": "invalid"}]},
        {"filters": [{"kind": "confusion", "model": "A", "cell": "unknown"}]},
        {"filters": [{"kind": "feature", "predicate": {"column": "amount", "operator": "exec"}}]},
    ],
)
def test_invalid_row_requests_return_readable_422(
    client: TestClient,
    oracle_path: Path,
    options: dict,
) -> None:
    version = _load(client, oracle_path)
    assert _response(_post(client, "/api/rows", version, **options), 422).json()["detail"]
    assert _response(_post(client, "/api/rows", version)).json()["total"] == 6


@pytest.mark.parametrize(
    "endpoint",
    ["/api/dataset/inspect", "/api/dataset/load", "/api/export/rows", "/api/export/snapshot"],
)
@pytest.mark.parametrize(
    "failure",
    [
        "missing_token",
        "bad_token",
        "host",
        "port",
        "origin",
        "site",
    ],
)
def test_protected_endpoints_reject_untrusted_requests(
    client: TestClient,
    oracle_path: Path,
    endpoint: str,
    failure: str,
) -> None:
    version = _load(client, oracle_path)
    headers = _auth(client)
    if failure == "missing_token":
        headers.clear()
    elif failure == "bad_token":
        headers[TOKEN] = "not-the-issued-token"
    elif failure == "host":
        headers["Host"] = "not-loopback.invalid:8421"
    elif failure == "port":
        headers["Host"] = "127.0.0.1:8422"
    elif failure == "origin":
        headers["Origin"] = "http://cross-origin.invalid"
    else:
        headers["Sec-Fetch-Site"] = "cross-site"
    body = {"path": str(oracle_path), "y_true": "y", "models": {"A": "A"}, "id_col": "id"}
    if endpoint.startswith("/api/export/"):
        body = {
            "dataset_version": version,
            "format": "csv" if endpoint.endswith("/rows") else "json",
        }
    _response(client.post(endpoint, json=body, headers=headers), 403)
    assert _response(client.get("/api/state")).json()["dataset_version"] == version


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_same_origin_loopback_authorities_are_allowed(client: TestClient, host: str) -> None:
    authority = f"{host}:8421"
    _response(
        client.get(
            "/api/state",
            headers={
                "Host": authority,
                "Origin": f"http://{authority}",
                "Sec-Fetch-Site": "same-origin",
            },
        )
    )


def test_launch_tokens_are_per_app() -> None:
    with (
        TestClient(create_app(), base_url=BASE) as first,
        TestClient(create_app(), base_url=BASE) as second,
    ):
        a, b = _auth(first)[TOKEN], _auth(second)[TOKEN]
        assert a and b and a != b
        home = _response(first.get("/"))
        assert f'<meta name="evalscope-token" content="{a}">' in home.text
        assert b not in home.text
        assert home.headers["cache-control"] == "no-store"
        assert "connect-src 'self'" in home.headers["content-security-policy"]


def test_concurrent_request_points_stay_isolated(
    client: TestClient,
    oracle_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _load(client, oracle_path)
    original = routes.analyze_context
    arrived = Barrier(3)
    release = Event()

    def hold(context, **options):
        arrived.wait(timeout=5)
        assert release.wait(5), "test did not release concurrent calculations"
        return original(context, **options)

    monkeypatch.setattr(routes, "analyze_context", hold)

    def request(threshold: float) -> dict:
        point = default_point("A", "prob", threshold, Costs()).model_dump(mode="json")
        return _response(
            _post(client, "/api/overview", version, points={"A": point}, inference=False)
        ).json()

    with ThreadPoolExecutor(max_workers=3) as pool:
        one, two = pool.submit(request, 0.5), pool.submit(request, 0.85)
        try:
            arrived.wait(timeout=5)
            # Row and setup requests remain responsive with both analysis workers occupied.
            state = pool.submit(client.get, "/api/state")
            assert _response(state.result(timeout=3)).json()["dataset_version"] == version
            page = pool.submit(_post, client, "/api/rows", version, filters=[FN])
            done, _ = wait((page,), timeout=3)
            rows_responsive = page in done
        finally:
            release.set()
        half, strict = one.result(timeout=5), two.result(timeout=5)
        assert _ids(_response(page.result(timeout=5)).json()) == ["r3", "r2"]
    assert half["dataset_version"] == strict["dataset_version"] == version
    assert half["confusions"]["A"] == {"TP": 1, "FP": 1, "FN": 2, "TN": 2}
    assert strict["confusions"]["A"] == {"TP": 1, "FP": 0, "FN": 2, "TN": 3}
    assert half["confusions"]["B"] == strict["confusions"]["B"]
    assert half["curves"]["A"] == strict["curves"]["A"]
    assert rows_responsive, "Explorer rows waited for an analysis worker to finish"


def test_replacement_during_inflight_analysis_returns_409_not_old_payload(
    client: TestClient,
    oracle_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = _load(client, oracle_path)
    entered, release = Event(), Event()
    original = routes.analyze_context

    def hold(context, **options):
        if context.dataset.metadata.row_count == 6:
            entered.set()
            assert release.wait(5), "test did not release in-flight calculation"
        return original(context, **options)

    monkeypatch.setattr(routes, "analyze_context", hold)
    replacement = tmp_path / "replacement.csv"
    replacement.write_text("id,y,A,B\nnew1,1,.9,.6\nnew2,0,.2,.1\n", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=1) as pool:
        in_flight = pool.submit(_post, client, "/api/overview", old, inference=False)
        try:
            assert entered.wait(5), "old request did not enter calculation"
            new = _load(client, replacement)
            assert new != old
            assert _response(client.get("/api/state")).json()["dataset_version"] == new
            rows = _response(_post(client, "/api/rows", new, sort_by="id")).json()
            assert _ids(rows) == ["new1", "new2"]
        finally:
            release.set()
        stale = _response(in_flight.result(timeout=5), 409)
    assert "refresh" in stale.text.lower() and "confusions" not in stale.json()
    assert _response(_post(client, "/api/overview", old, inference=False), 409).json()["detail"]
    current = _response(_post(client, "/api/overview", new, inference=False)).json()
    assert current["dataset_version"] == new
    assert current["metadata"]["row_count"] == 2
    assert current["confusions"]["A"] == {"TP": 1, "FP": 0, "FN": 0, "TN": 1}


def test_failed_overview_retries_and_equivalent_point_maps_hit_cache(
    client: TestClient,
    oracle_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = _load(client, oracle_path)
    original = routes.analyze_context
    calls = 0

    def fail_once(context, **options):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("synthetic analysis failure")
        return original(context, **options)

    monkeypatch.setattr(routes, "analyze_context", fail_once)
    a = default_point("A", "prob", 0.5, Costs()).model_dump(mode="json")
    b = default_point("B", "prob", 0.5, Costs()).model_dump(mode="json")

    def overview(points: dict) -> Response:
        return _post(client, "/api/overview", version, points=points, inference=False)

    failed = _response(overview({"A": a, "B": b}), 422)
    assert "synthetic analysis failure" in failed.text
    first = _response(overview({"A": a, "B": b})).json()
    assert _response(overview({"B": b, "A": a})).json() == first
    assert calls == 2
    expensive = a | {"costs": a["costs"] | {"fn": 5}}
    changed = _response(overview({"A": expensive, "B": b})).json()
    assert calls == 3
    assert changed["leaderboard"]["A"]["expected_cost"]["value"] == pytest.approx(11 / 6)
    assert first["leaderboard"]["A"]["expected_cost"]["value"] == 0.5
