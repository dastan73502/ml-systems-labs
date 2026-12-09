"""API tests with FastAPI's TestClient."""
import json

import numpy as np

from service.preprocess import normalize


def image(images, i=0):
    return normalize(images[i]).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model"] == "model.onnx" and len(body["model_sha256"]) == 64


def test_predict_returns_valid_distribution(client, test_set):
    images, labels = test_set
    r = client.post("/predict", json={"image": image(images)})
    assert r.status_code == 200
    body = r.json()
    p = np.array(body["probabilities"])
    assert p.shape == (10,) and np.all(p >= 0) and abs(p.sum() - 1) < 1e-5
    assert body["predicted_class"] == int(p.argmax())
    assert body["confidence"] == max(body["probabilities"])
    assert body["predicted_class"] == labels[0]          # first test image is an ankle boot


def test_predict_is_deterministic(client, test_set):
    a = client.post("/predict", json={"image": image(test_set[0], 3)}).json()
    b = client.post("/predict", json={"image": image(test_set[0], 3)}).json()
    assert a["probabilities"] == b["probabilities"]


def test_wrong_shape_is_400(client):
    r = client.post("/predict", json={"image": np.zeros((14, 28)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["details"][0]


def test_unnormalized_pixels_are_400(client):
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400
    assert "normalized" in r.json()["details"][0]


def test_missing_field_is_400(client):
    r = client.post("/predict", json={"img": []})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid request body"


def test_non_numeric_is_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400


def test_request_is_logged(client, test_set):
    import service.app as app_module
    before = app_module.LOG_PATH.read_text().count("\n") if app_module.LOG_PATH.exists() else 0
    client.post("/predict", json={"image": image(test_set[0], 5)})
    lines = app_module.LOG_PATH.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in rec
