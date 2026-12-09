"""Shared benchmark harness for Lab 9 (see ../protocol.md)."""
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "lab07" / "src"))

WARMUP = 10
REPS = 100
SEED = 42
MODEL_PT = ROOT / "lab07" / "results" / "models"
MODEL_ONNX = ROOT / "lab08" / "results" / "models" / "student_distilled.onnx"


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment():
    import onnxruntime
    return {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__, "torch_threads": torch.get_num_threads()}


def load_student():
    from common import load_model  # lab07
    return load_model("student_distilled", MODEL_PT)


def test_images(n=None):
    from common import load_tensors  # lab07
    x, _ = load_tensors()["test"]
    g = torch.Generator().manual_seed(SEED)
    x = x[torch.randperm(len(x), generator=g)]
    return x if n is None else x[:n]


def time_calls(fn, x, warmup=WARMUP, reps=REPS):
    """Returns (warm-up timings, measured timings) in milliseconds."""
    warm, meas = [], []
    for i in range(warmup + reps):
        t0 = time.perf_counter_ns()
        fn(x)
        dt = (time.perf_counter_ns() - t0) / 1e6
        (warm if i < warmup else meas).append(dt)
    return warm, meas


def percentile(values, q):
    """Nearest-rank percentile."""
    s = sorted(values)
    k = max(1, int(np.ceil(q / 100 * len(s))))
    return s[k - 1]


def stats(values):
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "p99": percentile(values, 99),
            "mean": statistics.mean(values), "std": statistics.stdev(values), "min": min(values),
            "max": max(values), "n": len(values)}


def write_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2))


def read_json(name):
    return json.loads((RESULTS / name).read_text())
