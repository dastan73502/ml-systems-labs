# Lab 10: Deployment and MLOps

The final Fashion-MNIST model is served as a FastAPI REST service. The lab adds unit, API and regression tests, a GitHub Actions workflow that runs them on every push, a Locust load test, per-request logging, drift detection with alerts, and a retraining policy.

## How to run

```
cd lab10
pip install -r requirements.txt
uvicorn service.app:app --port 8000          # GET /health, POST /predict
python -m pytest                             # 29 tests
python loadtest/run_loadtest.py              # Locust at 1, 10, 50, 100 users
python scripts/simulate_drift.py             # normal traffic, then shifted traffic -> alert
python -m service.monitoring                 # drift check on the last 500 logged requests
```

| File | Task |
|---|---|
| `scripts/build_artifacts.py` | 1. Copies the final model, writes the model card, drift reference and fixed test set (needs torch; outputs committed) |
| `model/model.onnx`, `model/model_card.json` | 1. Final artifact and its provenance |
| `service/schema.py` | 1. Input/output schema |
| `service/preprocess.py` | normalisation, validation, input hash |
| `service/app.py` | 2, 6. FastAPI app, request log |
| `service/monitoring.py` | 6. KS test, PSI, alerts, retraining policy |
| `tests/` | 3. Preprocessing unit tests, API tests (`TestClient`), regression and monitoring tests |
| `loadtest/` | 4. Locust file and runner |
| `../.github/workflows/lab10-ci.yml` | 5. CI |
| `logs/requests.jsonl`, `logs/alerts.jsonl` | 6. Drift demonstration |

## 1. Model artifact and schema

**Final model:** the distilled student CNN from Lab 7, exported to ONNX in Lab 8 (`model/model.onnx`, 415 KB, 105,866 parameters). Lab 8 test accuracy: **0.9100** on the 10k test set. It was chosen because it is the fastest single-image variant under ONNX Runtime (0.04 ms), and serving it needs only `onnxruntime` + NumPy, no PyTorch. `model_card.json` records the source path, the SHA-256 of the file, the Lab 8 accuracy and the regression threshold. `/health` returns the same SHA-256, so it is always possible to check which model a running service has loaded.

| | schema |
|---|---|
| input | JSON `{"image": [[28 floats] × 28]}`: one 28×28 grayscale image, float32, normalized with the training transform `(pixel/255 − 0.2860) / 0.3530`, so every value is in [−0.8102, 2.0227] |
| output | `{"probabilities": [10 floats, sum 1], "predicted_class": int, "label": str, "confidence": float, "latency_ms": float}` |

## 2. REST service

- **Model loaded once at start-up** in the FastAPI `lifespan` hook. The ONNX Runtime session is stored in `app.state` and shared by all requests, so no request ever pays the cold-start cost measured in Lab 9.
- `POST /predict`: validate → ONNX Runtime → softmax → response + log line.
- `GET /health`: status, model file name, model SHA-256, uptime.
- **Validation with clear 400 errors.** FastAPI answers schema errors with 422 by default; a custom handler maps them to 400. Image errors (`InputError`) also return 400 with a message the client can act on, for example:
  - `image must have shape [28, 28], got [14, 28]`
  - `values must be normalized pixels in [-0.8102, 2.0227] (x/255 - 0.286) / 0.353; got min 255.0000, max 255.0000` (raw pixels sent without normalising)
  - `image contains NaN or infinite values`
  - `body.image: Field required` (missing field)

## 3. Tests (pytest)

29 tests, ~1 s, with no PyTorch needed:

| file | what it checks |
|---|---|
| `test_preprocess.py` (13) | normalisation equals the training transform; uint8 and float input agree; range endpoints; validation rejects wrong shapes, ragged rows, out-of-range, NaN; hash is deterministic; softmax is stable |
| `test_api.py` (8) | `/health`; `/predict` returns a valid distribution, the argmax and the correct class for a known image; determinism; 400 for wrong shape, raw pixels, missing field, non-numeric values; every request is logged with the required fields |
| `test_regression.py` (2) | **accuracy on the fixed 1,000 test images (`tests/data/test_1000.npz`) ≥ 0.89** = Lab 8 accuracy 0.9100 − 0.02; service and offline model give the same predictions |
| `test_monitoring.py` (6) | no drift alert on real images, alert on brightness-shifted images, PSI sanity checks, too-few-requests guard, both retraining rules |

Current accuracy on the fixed 1,000 images: **0.9160** (threshold 0.8900). The fixed set is stored as uint8 in the repo, so CI does not need to download the dataset and always tests the same images.

## 4. Load test (Locust)

One uvicorn worker, ONNX Runtime with 1 intra-op thread, closed loop (each user sends the next request as soon as the previous answer arrives), 30 s per level. Client and server share the same 2 vCPUs.

| users | requests | failures | req/s | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14,297 | 0 | 476 | 2 ms | 2 ms | 3 ms |
| 10 | 17,749 | 0 | 591 | 16 ms | 25 ms | 30 ms |
| 50 | 17,665 | 0 | 588 | 83 ms | 120 ms | 140 ms |
| 100 | 17,822 | 0 | 594 | 170 ms | 220 ms | 260 ms |

(Locust reports percentiles rounded to whole milliseconds.)

| where measured | p50 | p95 |
|---|---:|---:|
| Lab 9 offline, ONNX Runtime batch 1 (model only) | 0.039 ms | 0.080 ms |
| inside the service: validation + ONNX Runtime + softmax (request log, all levels) | 0.64 ms | 4.5 ms |
| Locust client, 1 user (HTTP round trip) | 2 ms | 2 ms |

- **Online is ~50x slower than offline at the same concurrency of 1.** The model itself is 0.04 ms of a ~2 ms request. The rest goes to JSON parsing of 784 numbers, Pydantic validation of nested lists, the NumPy conversion, writing the log line, the HTTP round trip over the loopback, and the Locust client itself.
- **Throughput saturates at ~590 req/s** from 10 users up. Beyond that, more users only add queueing. Latency grows linearly with the number of users, as Little's law predicts (100 users / 594 req/s = 168 ms, observed p50 170 ms). The limit is CPU: one Python process handles HTTP + JSON, and Locust uses the other core. No request failed even at 100 users.
- Even inside the service, p95 (4.5 ms) is 7x p50: requests wait for the GIL and the thread pool while others are being parsed.
- To scale: more uvicorn workers (one per core), a binary input format (e.g. base64 of uint8 bytes instead of JSON floats, 10x less to parse), and batching concurrent requests.

## 5. Continuous integration (GitHub Actions)

`.github/workflows/lab10-ci.yml` runs on every push and pull request (all branches): checkout → Python 3.11 → install `numpy scipy onnxruntime fastapi uvicorn httpx pytest` → `python -m pytest -v` in `lab10/`.

| run | branch / commit | result |
|---|---|---|
| [#48362040162](https://github.com/dastan73502/ml-systems-labs/actions/runs/48362040162) | `main`, 6c811a4 | **passed**: 29 tests |
| [#48362366035](https://github.com/dastan73502/ml-systems-labs/actions/runs/48362366035) | `ci-failing-demo`, 7742bb4 | **failed** (deliberately): 2 tests |

**Deliberately failing run.** The branch `ci-failing-demo` changes one line in `service/schema.py`: normalization `(0.2860, 0.3530)` → `(0.5, 0.5)`, a typical training/serving skew bug. The service still starts, answers every request with HTTP 200 and valid-looking probabilities. CI catches it twice:

- `test_normalize_uint8_matches_training_transform` fails: preprocessing no longer equals the training transform;
- `test_accuracy_on_fixed_1000_images` fails: accuracy drops to **0.868 < 0.890**. The model still gets most images right, so a manual smoke test would not have noticed.

The bug stays on its branch and never reaches `main`.

There was also an unplanned failing run on `main` ([#48361647233](https://github.com/dastan73502/ml-systems-labs/actions/runs/48361647233)). The repository-wide `.gitignore` rule `data/` had also excluded `lab10/tests/data/test_1000.npz`. The tests passed locally, where the file exists, but the clean CI checkout did not have it. Commit 6c811a4 adds the file and an exception in `lab10/.gitignore`. This is exactly the kind of "works on my machine" problem that CI is there to find.

## 6. Monitoring

**Request log.** Every `/predict` call appends one JSON line to `logs/requests.jsonl`:

```json
{"time": 1796837036.996, "input_hash": "47e4dcdf18c1beb6", "prediction": 9, "confidence": 0.99990,
 "latency_ms": 0.585, "input_mean": -0.3361, "input_std": 0.7632}
```

`input_hash` is the first 16 hex characters of the SHA-256 of the input tensor: it identifies repeated inputs without storing the image. `input_mean` and `input_std` are two summary statistics of the input, logged for the drift detector.

**Drift detection** (`service/monitoring.py`). The reference distribution is the per-image mean and standard deviation of the 55,000 training images (`model/reference.npz`). The last 500 requests are compared with the reference using a two-sample KS test (`scipy.stats.ks_2samp`) and PSI (10 bins at the reference deciles). **Alert if p < 0.01 or PSI > 0.2** on any feature; alerts are appended to `logs/alerts.jsonl` and printed.

**Simulation** (`scripts/simulate_drift.py`, through the real app):

| phase | requests | input_mean: KS p / PSI | input_std: KS p / PSI | mean confidence | result |
|---|---:|---|---|---:|---|
| real test images | 500 | 0.455 / 0.015 | 0.622 / 0.013 | 0.948 | ok |
| same kind of images, brightness +0.5 (≈ +45/255 per pixel) | 500 | **3.6e-114 / 3.02** | **6.0e-14 / 0.81** | 0.858 | **DRIFT ALERT** |

The 1,000 requests are in `logs/requests.jsonl` and the alert in `logs/alerts.jsonl`. The shifted images are still valid inputs (inside the allowed range), so validation accepts them. Only monitoring notices that the input distribution has moved. The model's mean confidence dropped from 0.95 to 0.86, which is a second, label-free warning sign.

**Retraining policy** (`should_retrain`, tested in `test_monitoring.py`):

1. Retrain if a drift alert occurs on **3 consecutive days**. A single day can be a one-off batch of unusual inputs; three days means the input distribution has really changed.
2. Retrain if accuracy on a freshly labelled sample of production requests drops by **more than 5 percentage points** below the deployment accuracy (0.9100), regardless of drift. This catches concept drift, where inputs look the same but what they mean changes, which input statistics cannot detect.
3. Retraining uses the Lab 6 pipeline with the new data added. The new model must pass the same CI regression test before it replaces the current one.

In the simulation: day 1 with drift → no retraining yet; 3 drift days → retrain; −6 points on a labelled sample → retrain (`results/drift_report.json`).

**Two sources of hidden technical debt in this system:**

1. **Training/serving skew through duplicated preprocessing.** The normalisation constants (0.2860, 0.3530) live in the training code (Lab 6/7 `transforms.Normalize`) and again in `service/schema.py`, and each client must normalise too. Nothing ties them together. If the model is retrained with different constants, every component still "works" but predictions silently degrade. Mitigation: put the constants in the model card or inside the ONNX graph, and test them against the training config. The unit test `test_normalize_uint8_matches_training_transform` only pins the current value.
2. **Undeclared, manually copied model artifact (no lineage).** `model/model.onnx` is a copy of a Lab 8 file made by a script. Its link to the training data, code version and hyperparameters is only a path string in `model_card.json`. The MLflow runs of Lab 6 are not connected to it, and the drift reference is computed separately. Retraining could update one of these without the others (e.g. a new model with an old drift reference, which then raises false alerts). Mitigation: a model registry entry that versions model, reference statistics and threshold together.

Smaller debts: the drift monitor watches only two global statistics (a shift that keeps mean and std unchanged, e.g. rotated images, goes unnoticed), and `requests.jsonl` grows without rotation.

## 7. Individual project milestone: deployed prototype

`../project/serve.py`: FastAPI service for the income classifier. A raw census record (JSON with the 14 original attributes, validated by Pydantic: ranges, `sex` in {Male, Female}, required fields → 400) goes to the Lab 4 preprocessor + MLP, which are loaded once at start-up. The response is `{"p_over_50k", "label", "latency_ms"}`, plus `/health`. Tests: `project/tests/test_serve.py` (7 tests). Example request: `project/example_request.json`. Docker was not used (optional).
