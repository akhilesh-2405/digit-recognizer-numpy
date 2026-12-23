import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_sample_is_classified_correctly_mostly(client):
    hits = 0
    for _ in range(30):
        s = client.get("/api/sample").json()
        hits += client.post("/api/predict", json={"pixels": s["pixels"]}).json()["digit"] == s["label"]
    assert hits >= 25


def test_predict_returns_distribution(client):
    r = client.post("/api/predict", json={"pixels": [8.0] * 64})
    assert r.status_code == 200 and abs(sum(r.json()["probabilities"]) - 1) < 1e-6


@pytest.mark.parametrize("pixels", [[1.0] * 10, [99.0] * 64])
def test_invalid_input_rejected(client, pixels):
    assert client.post("/api/predict", json={"pixels": pixels}).status_code == 422


def test_metrics(client):
    assert client.get("/api/metrics").json()["test_accuracy"] > 0.9
