"""Lab 8 reuses the models and helpers from Lab 7 (models are loaded from lab07/results/models)."""
import io
import json
import platform
import sys
from pathlib import Path

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR.parent / "lab07" / "src"))

from common import (CNN, MODELS_DIR, evaluate, latency_ms, load_model, load_tensors, loaders,  # noqa: E402,F401
                    macs, n_params)

RESULTS = LAB_DIR / "results"
RESULTS.mkdir(exist_ok=True)
QMODELS = RESULTS / "models"
QMODELS.mkdir(exist_ok=True)

# fbgemm = x86 (Intel/AMD) kernels, qnnpack = ARM (Apple Silicon, phones)
BACKEND = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
torch.backends.quantized.engine = BACKEND


def model_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def write_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2))


def read_json(name):
    return json.loads((RESULTS / name).read_text())
