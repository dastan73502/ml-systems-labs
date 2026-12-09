import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from serve import app  # noqa: E402

EXAMPLE = json.loads((PROJECT / "example_request.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["p_over_50k"] <= 1 and body["label"] in (">50K", "<=50K")
    assert body["latency_ms"] > 0   # latency target is measured in train_baseline.py, not asserted here


def test_unknown_category_is_handled(client):
    r = client.post("/predict", json={**EXAMPLE, "native-country": "Atlantis"})
    assert r.status_code == 200          # one-hot encoder ignores unseen categories


@pytest.mark.parametrize("field, value", [("age", 5), ("sex", "X"), ("hours-per-week", 0)])
def test_invalid_record_is_400(client, field, value):
    r = client.post("/predict", json={**EXAMPLE, field: value})
    assert r.status_code == 400


def test_missing_field_is_400(client):
    body = dict(EXAMPLE)
    body.pop("age")
    assert client.post("/predict", json=body).status_code == 400
