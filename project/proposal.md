# Individual project proposal: compact income classifier for on-device inference

**Student:** Dastan Zharylkassyn, ID 73502, Vistula University, ML Systems
**Repository folder:** `project/` (baseline: Lab 8, deployed prototype: Lab 10)

## Problem

Predict whether a person's annual income is above $50K from 14 census attributes. The model is meant to
run inside a small form or kiosk application (for example a benefits pre-screening form) on an ordinary
laptop or phone CPU, without sending the record to a server. That makes model size and single-request
latency hard constraints, not afterthoughts, and keeps personal data on the device.

## Dataset

UCI Adult (1994 US Census), 48,842 rows, 6 numeric + 8 categorical features, binary label, about 24%
positive. Loaded with `fetch_openml(name="adult", version=2)` (or the same data as a local CSV). The Lab 4
pipeline is reused unchanged: schema validation, stratified 70/30 split before any cleaning, train-only
de-duplication, median/mode imputation, 1st/99th percentile clipping, scaling and one-hot encoding fitted on
train only, plus the two derived features from Lab 4 (`capital_net`, `hours_per_age`). 15% of the training
split is held out for early stopping and for choosing the decision threshold; the test split is used once.
Known data issues (from the Lab 4 data card): 1994 data, sex/race imbalance, `?` missing values.

## Success metric

- **Primary:** F1 for the `>50K` class on the held-out test split, **≥ 0.68**, i.e. clearly above the
  Lab 4 LogisticRegression baseline (F1 0.670). Accuracy and ROC-AUC are reported alongside.
- The optimized model may lose at most **0.01 F1** relative to the unoptimized project baseline.

## Deployment constraints

| constraint | target | how it is measured |
|---|---|---|
| latency | **≤ 50 ms** p95 per single request | raw JSON record → preprocessing → model → answer, CPU, batch 1, 200 requests after warm-up |
| size | **≤ 5 MB** | model file + fitted preprocessor on disk |
| hardware | laptop CPU, no GPU; ARM phone as a stretch | `fbgemm` on x86, `qnnpack` on ARM |
| privacy | no record leaves the device | inference only, no logging of raw attributes in the app |

## Planned optimization

1. **Knowledge distillation** (main technique): teacher = a wide MLP (and a gradient-boosted model for
   comparison) trained on the processed features; student = an MLP with ≤ 5k parameters trained on
   `alpha * BCE + (1 - alpha) * T^2 * KL` soft targets, as in Lab 7.
2. **Post-training int8 quantization** of the student (dynamic for `nn.Linear`, Lab 8), then ONNX export
   and a check that ONNX Runtime outputs match PyTorch within 1e-4.
3. Profile the end-to-end request. The first baseline measurement shows that the pandas/sklearn
   preprocessing, not the MLP, dominates latency (≈ 11 ms median, 16 ms p95 per request for a 22k-parameter MLP), so the
   preprocessor will be rewritten as plain NumPy lookups (one-hot by index, stored medians/clip bounds)
   and exported together with the model.

## Plan and milestones

| lab | milestone |
|---|---|
| 6 | this proposal |
| 8 | data pipeline from Lab 4 + trained baseline + `results/metrics.json` |
| 10 | deployed prototype: FastAPI `/predict` + `/health`, tests |
| after | distillation + quantization, final comparison table against the constraints |

## Risks

Tabular models are already small, so the gain from compression is mostly in latency of the whole request
rather than model size. If the student loses more than 0.01 F1, keep the baseline MLP and only quantize.
Fairness metrics by sex and race are out of scope for the course, but are reported as a known limitation.
