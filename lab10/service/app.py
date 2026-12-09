"""Task 2 + 6: FastAPI inference service with request logging.

    uvicorn service.app:app --port 8000          (from lab10/)

The ONNX model is loaded once at start-up (lifespan) and shared by all requests.
Every /predict call is appended to logs/requests.jsonl for monitoring.
"""
import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .preprocess import InputError, input_hash, softmax, validate
from .schema import CLASSES, HealthResponse, PredictRequest, PredictResponse

LAB_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", LAB_DIR / "model" / "model.onnx"))
LOG_PATH = Path(os.environ.get("REQUEST_LOG", LAB_DIR / "logs" / "requests.jsonl"))
THREADS = int(os.environ.get("ORT_THREADS", "1"))


class RequestLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def log(self, record):
        line = json.dumps(record) + "\n"
        with self.lock, open(self.path, "a") as f:
            f.write(line)


@asynccontextmanager
async def lifespan(app: FastAPI):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    app.state.session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    app.state.input_name = app.state.session.get_inputs()[0].name
    app.state.model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    app.state.started = time.time()
    app.state.logger = RequestLogger(LOG_PATH)
    yield


app = FastAPI(title="Fashion-MNIST classifier", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    # schema errors (missing field, wrong JSON types) are client errors too: answer 400, not 422
    details = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(status_code=400, content={"error": "invalid request body", "details": details})


@app.exception_handler(InputError)
async def bad_input(request: Request, exc: InputError):
    return JSONResponse(status_code=400, content={"error": "invalid image", "details": [str(exc)]})


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model=MODEL_PATH.name, model_sha256=app.state.model_sha256,
                          uptime_s=time.time() - app.state.started)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    x = validate(req.image)
    logits = app.state.session.run(None, {app.state.input_name: x})[0][0]
    probs = softmax(logits.astype(np.float64))
    cls = int(probs.argmax())
    latency_ms = (time.perf_counter() - t0) * 1000
    app.state.logger.log({
        "time": time.time(), "input_hash": input_hash(x), "prediction": cls, "confidence": float(probs[cls]),
        "latency_ms": latency_ms,
        # summary statistics of the input, used by the drift monitor (the raw image is not stored)
        "input_mean": float(x.mean()), "input_std": float(x.std()),
    })
    return PredictResponse(probabilities=probs.tolist(), predicted_class=cls, label=CLASSES[cls],
                           confidence=float(probs[cls]), latency_ms=latency_ms)
