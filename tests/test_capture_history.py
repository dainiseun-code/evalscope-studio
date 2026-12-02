from fastapi.testclient import TestClient

from evalscope.server.app import create_app


def test_capture_keeps_only_actually_computed_compatible_directions():
    with TestClient(create_app(token="t"), base_url="http://localhost:8421") as client:
        headers = {"X-EvalScope-Token": "t"}
        version = client.post(
            "/api/dataset/load", json={"preset": "six-row"}, headers=headers
        ).json()["dataset_version"]
        base = {"dataset_version": version}

        def capture(**params):
            response = client.post(
                "/api/export/snapshot",
                json={**base, "format": "json", "no_samples": True, **params},
                headers=headers,
            )
            response.raise_for_status()
            return {
                tuple(run["pair"])
                for run in response.json()["slice_runs"]
                if run["lens"] == "model_b_regression"
            }

        assert capture() == {("A", "B")}
        client.post("/api/compare", json={**base, "a": "B", "b": "A"}).raise_for_status()
        assert capture() == {("A", "B"), ("B", "A")}
        assert capture(threshold=0.9) == {("A", "B")}
