"""API contract tests via FastAPI's TestClient (no network/server needed)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _client(trained):
    import mlpipe.api as api

    api.reset_model_cache()
    return TestClient(api.app), api


def test_health(trained):
    client, _ = _client(trained)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "v1"


def test_model_info(trained):
    client, _ = _client(trained)
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "v1"
    assert "roc_auc" in body["metrics"]


def test_predict_returns_valid_output(trained):
    client, _ = _client(trained)
    payload = {
        "num_0": 0.5, "num_1": -1.2, "num_2": 0.3,
        "num_3": 2.1, "num_4": -0.7, "num_5": 1.0, "segment": "A",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == "v1"


def test_predict_rejects_invalid_schema(trained):
    client, _ = _client(trained)
    r = client.post("/predict", json={"num_0": "not-a-number"})
    assert r.status_code == 422  # pydantic validation error


def test_predict_is_deterministic(trained):
    client, _ = _client(trained)
    payload = {
        "num_0": 1.0, "num_1": 1.0, "num_2": 1.0,
        "num_3": 1.0, "num_4": 1.0, "num_5": 1.0, "segment": "B",
    }
    r1 = client.post("/predict", json=payload).json()
    r2 = client.post("/predict", json=payload).json()
    assert r1 == r2
