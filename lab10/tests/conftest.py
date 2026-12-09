import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    os.environ["REQUEST_LOG"] = str(tmp_path_factory.mktemp("logs") / "requests.jsonl")
    from fastapi.testclient import TestClient
    import service.app as app_module
    app_module.LOG_PATH = Path(os.environ["REQUEST_LOG"])
    with TestClient(app_module.app) as c:      # runs the lifespan: model loaded once
        yield c


@pytest.fixture(scope="session")
def test_set():
    d = np.load(LAB / "tests" / "data" / "test_1000.npz")
    return d["images"], d["labels"]


@pytest.fixture(scope="session")
def model_card():
    return json.loads((LAB / "model" / "model_card.json").read_text())
