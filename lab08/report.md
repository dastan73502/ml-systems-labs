# Lab 08: Quantization and export

Manual int8/int4/int2 quantization of one weight tensor, post-training dynamic and static int8 quantization of the Lab 7 models, ONNX export with a numerical check, and a comparison of all variants (alone and combined with pruning or distillation) for four deployment targets. The individual-project baseline is committed in `../project/`.

## How to run

```
cd lab08
python src/manual_quant.py   # 1
python src/ptq.py            # 2, 3, 5 (dynamic/static, calibration study, combinations)
python src/export_onnx.py    # 4
python src/compare.py        # 5 (table + plot)
```

Models come from `../lab07/results/models/`. Quantized TorchScript models and ONNX files are written to `results/models/`. Hardware: 2-vCPU Intel Xeon (x86, AVX-512 VNNI), PyTorch 2.15, ONNX Runtime 1.29. **Quantization backend: `fbgemm`** (chosen automatically in `src/qcommon.py`: `qnnpack` on arm64/Apple Silicon, `fbgemm` on Intel/AMD).

## 1. Manual quantization of one tensor

Tensor: `fc1.weight` of the Lab 7 baseline (312 × 3136, 98% of all parameters), max|w| = 0.536, std = 0.040. Symmetric quantization with zero-point 0:

```
qmax  = 2^(bits-1) - 1                          # 127, 7, 1
scale = max|W| / qmax                           # per-tensor: one scale; per-channel: one per output row
q     = clamp(round(W / scale), -qmax, qmax)    # int8 storage
W_hat = q * scale
```

The table's last column puts `W_hat` back into the network (all other layers fp32) to show what the error means for accuracy.

![manual](results/manual_quant.png)

| bits | scaling | levels used | MSE | SQNR | weights → 0 | model test acc |
|---:|---|---:|---:|---:|---:|---:|
| 8 | per-tensor | 179 of 255 | 1.49e-6 | 30.4 dB | 6.9% | 0.9185 |
| 8 | per-channel | 255 | **2.48e-7** | **38.2 dB** | 1.5% | 0.9186 |
| 4 | per-tensor | 13 of 15 | 3.55e-4 | 6.6 dB | 76.4% | 0.9209 |
| 4 | per-channel | 15 | 8.17e-5 | 13.0 dB | 26.3% | 0.9197 |
| 2 | per-tensor | 3 | 1.63e-3 | 0.0 dB | 100% | **0.1490** |
| 2 | per-channel | 3 | 1.42e-3 | 0.6 dB | 88.3% | 0.7987 |

(fp32 accuracy: 0.9184.)

- Every bit removed roughly multiplies the step size by 2. In theory that costs 6 dB of SQNR per bit; here 8 → 4 bits costs 24-25 dB.
- **Per-channel is 4-6x better in MSE** at 8 and 4 bits. The weight distribution is long-tailed (std 0.04, max 0.54). With one global scale, the step is set by the single largest weight in the whole matrix, so most rows use only a few of the levels (179 of 255 at 8 bits, 13 of 15 at 4 bits). Per-channel scaling fits every row's own range.
- **8 bits is lossless** for accuracy. **4 bits** still keeps accuracy (0.92) even though per-tensor 4-bit sets 76% of the weights to 0. This is the same finding as Lab 7: fc1 tolerates 90% pruning, and 4-bit per-tensor is effectively magnitude pruning plus a coarse grid.
- **2 bits** (levels −s, 0, +s) breaks the model. Per-tensor: scale = max|w| and every weight below half of it rounds to 0. That is 100% of the weights (only a handful survive, shown as 100.0% after rounding), so the layer outputs only its bias and accuracy falls to chance. Per-channel keeps the largest weights of every row (12% non-zero, ternary) and reaches 0.80. Going below 4 bits needs quantization-aware training.
- MSE alone is a poor predictor of accuracy: 4-bit per-tensor has 4x the MSE of per-channel and slightly *higher* accuracy. Accuracy depends on which weights are hit (the many tiny ones) rather than on the average error.

## 2. Post-training dynamic quantization

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`: Linear weights are stored as int8 (per-tensor). Activations are quantized on the fly from each batch's own min/max, so no calibration is needed. Convolutions stay fp32, because dynamic quantization supports only Linear/LSTM-type layers.

| model | test acc | size | latency b1 | latency b64 |
|---|---:|---:|---:|---:|
| baseline fp32 | 0.9184 | 3,912 KB | 0.389 ms | 9.89 ms |
| baseline + dynamic int8 | **0.9186** | **1,038 KB (26.5%)** | 0.316 ms | 9.00 ms |

Size drops 3.8x, because fc1 holds 98% of the weights. Latency hardly changes: 75% of the MACs are in conv2, which is still fp32 (same Amdahl's-law argument as in Lab 7). Dynamic quantization is the right tool when Linear layers dominate the compute (MLPs, Transformers, LSTMs), not for this CNN.

## 3. Post-training static quantization

FX graph mode (`prepare_fx` → calibration → `convert_fx`) with `get_default_qconfig_mapping("fbgemm")`: per-channel int8 weights, per-tensor uint8 activations with histogram observers. Conv, ReLU and Linear run as int8 kernels from input to output. Calibration: **500 random training images** (seed 42).

| model | test acc | size | latency b1 | latency b64 |
|---|---:|---:|---:|---:|
| baseline + static int8 | 0.9161 (−0.2 pt) | 993 KB | 0.257 ms | **4.89 ms (2.0x)** |

Now the convolutions are int8 too, so batch-64 latency halves. On VNNI hardware, int8 does 4x more MACs per instruction than fp32 and moves 4x fewer bytes. The quant/dequant steps at the model boundaries and the requantization between layers eat part of that.

**Why the calibration set must represent real data.** Static quantization fixes the scale and zero-point of every activation tensor from what the observers saw during calibration. If calibration activations cover a different range than real inputs, the chosen ranges are wrong. Real activations above the range are clipped (saturation); a range that is too wide wastes most of the 256 levels on values that never occur (coarse rounding). The same baseline was calibrated with four different 500-image sets:

| calibration data | test acc |
|---|---:|
| 500 random training images | **0.9161** |
| 500 images of one class (T-shirt) | 0.9156 |
| 500 images of Gaussian noise | 0.9163 |
| 500 all-background (dark) images | **0.8534** |

The dark set gives every layer near-zero activations, so the ranges are far too narrow: every real image saturates and accuracy drops 6 points. The other two "wrong" sets happen to work for this model. T-shirt images use the full pixel range, and normalized Gaussian noise covers a range at least as wide as real images (a slightly wide range costs little at 8 bits). So the risk is asymmetric: the failure comes from calibration data that does not reach the real activation range. With a deeper model, with BatchNorm statistics, or at 4 bits, even a too-wide range costs accuracy. A small random sample of real training data is the safe default, which is why task 3 uses 500 random training images.

## 4. ONNX export and ONNX Runtime

`torch.onnx.export(..., opset_version=17, dynamic_axes={"image": {0: "batch"}})`, `onnx.checker.check_model`, then ONNX Runtime (CPUExecutionProvider, 2 threads) on 1,000 test images:

| model | .onnx size | max abs diff vs PyTorch | ≤ 1e-4 | same top-1 | PyTorch b1 | **ORT b1** | PyTorch b64 | **ORT b64** |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline | 3,910 KB | 9.5e-6 | yes | 100% | 0.548 ms | 0.184 ms | 10.44 ms | 2.45 ms |
| distilled student | 415 KB | 6.7e-6 | yes | 100% | 0.125 ms | **0.041 ms** | 4.38 ms | 0.82 ms |
| structured 50% | 982 KB | 6.7e-6 | yes | 100% | 0.105 ms | 0.035 ms | 5.27 ms | **0.80 ms** |

All three exports agree with PyTorch to about 1e-5, well inside the 1e-4 tolerance. The remaining difference is float32 rounding from a different operation order (fused kernels), not an export error. ONNX Runtime is **3x faster at batch 1 and 4-6x faster at batch 64** than eager PyTorch on the same fp32 weights. For models this small, PyTorch's per-operator dispatch overhead is a large part of the time. ORT runs a pre-optimised graph (constant folding, Conv+ReLU fusion, a static memory plan). Lab 9 checks whether this difference is larger than run-to-run variation.

## 5. Combined variants and deployment choice

![variants](results/variants.png)

| variant | test acc | size | size vs baseline | latency b1 | latency b64 | b64 speed-up |
|---|---:|---:|---:|---:|---:|---:|
| baseline (fp32) | 0.9184 | 3,912 KB | 100% | 0.389 ms | 9.89 ms | 1.0x |
| pruned: structured 50% (fp32) | 0.9226 | 984 KB | 25.2% | 0.165 ms | 3.90 ms | 2.5x |
| distilled student (fp32) | 0.9100 | 417 KB | 10.6% | **0.109 ms** | 4.10 ms | 2.4x |
| dynamic quant (baseline) | 0.9186 | 1,038 KB | 26.5% | 0.316 ms | 9.00 ms | 1.1x |
| static quant (baseline) | 0.9161 | 993 KB | 25.4% | 0.257 ms | 4.89 ms | 2.0x |
| **pruned + static int8** | **0.9233** | 258 KB | 6.6% | 0.206 ms | 3.56 ms | 2.8x |
| **distilled + static int8** | 0.9075 | **114 KB** | **2.9%** | 0.175 ms | **2.88 ms** | **3.4x** |
| pruned + dynamic int8 | 0.9220 | 264 KB | 6.8% | 0.146 ms | 5.14 ms | 1.9x |
| distilled + dynamic int8 | 0.9106 | 122 KB | 3.1% | 0.153 ms | 4.43 ms | 2.2x |

(PyTorch eager timings; the fp32 rows run 3-6x faster under ONNX Runtime, see task 4.)

- The techniques stack. Pruning or distillation removes structure (fewer channels), then int8 shrinks what is left by another 4x. Pruned + static int8 is **15x smaller than the baseline and slightly more accurate**. Distilled + static int8 is **34x smaller** for −1.1 points.
- At batch 1 the quantized models are *slower* than their fp32 versions (0.175 vs 0.109 ms for the student). For a single 28×28 image, the fixed cost of quantize/dequantize and of the int8 kernels' re-packing is larger than the arithmetic saved. int8 pays off once there is enough work per call (batch 64: 2.88 vs 4.10 ms).
- Static int8 on the distilled student costs 0.25 points: a small network has less redundancy to absorb rounding error than the over-parameterised pruned one (+0.07).

**Deployment choice:**

| target | typical constraint | variant | why |
|---|---|---|---|
| **Cloud** (server CPU/GPU, batched requests, accuracy first) | throughput, accuracy | **structured 50%, fp32, served with ONNX Runtime** (or + static int8) | best accuracy (0.9226-0.9233); ONNX Runtime does batch 64 in 0.80 ms at fp32. 1 MB does not matter on a server, and fp32 avoids recalibrating when the model is retrained |
| **Edge** (gateway / single-board computer CPU, small batches) | latency, a few MB of RAM | **pruned + static int8** | highest accuracy of all, 258 KB, 2.8x faster than the baseline at batch 64 and 0.2 ms per image; int8 kernels exist on x86 (fbgemm) and ARM (qnnpack) |
| **Mobile** (phone app, download size, battery) | app size, energy per inference | **distilled + static int8** (`qnnpack`) | 114 KB, 3.4x faster at batch 64, ~0.91 accuracy; full-int8 models can also be handed to mobile NPUs (NNAPI/Core ML). If the 1.5 points matter more than 140 KB, pruned + int8 |
| **TinyML** (microcontroller, ≤ 256 KB flash, ≤ 64 KB RAM, integer-only) | memory, no FPU | **distilled + static int8** | the only variant that fits in flash with room for code (114 KB; everything else is ≥ 258 KB). Static quantization is mandatory because MCU runtimes such as TFLite Micro run integer-only graphs. Largest activation: 16×28×28 int8 = 12.5 KB of RAM |

The final model for Lab 9 and Lab 10 is the **distilled student exported to ONNX** (fp32, 415 KB, test accuracy 0.9100). Under ONNX Runtime it is the fastest single-image variant measured here (0.041 ms). It needs no quantization backend on the serving machine, and the same file runs anywhere ONNX Runtime runs.

## 6. Individual project milestone

Committed in [`../project/`](../project/):

| file | content |
|---|---|
| `data_pipeline.py` | the Lab 4 pipeline reused (imports `lab04/pipeline`): ingest → validate → stratified 70/30 split → train-only de-duplication → preprocessor fitted on train only → 15% validation split |
| `train_baseline.py`, `model.py` | MLP 107-128-64-1 (22,145 params), early stopping on validation F1, threshold chosen on validation |
| `artifacts/` | `model.pt`, `preprocessor.joblib`, `feature_names.json` |
| `results/metrics.json` | test metrics, size, end-to-end latency, constraint check |
| `results/data_manifest.json` | split sizes, positive rates, SHA-256 of the processed arrays |

Baseline on the held-out test split (14,653 rows):

| model | accuracy | F1 (>50K) | ROC-AUC | size | p95 latency per request |
|---|---:|---:|---:|---:|---:|
| Lab 4 LogisticRegression | 0.8578 | 0.6696 | – | – | – |
| **project MLP baseline** | 0.8436 (threshold 0.41) / 0.8570 (0.5) | **0.6997** | 0.9142 | 102 KB | 15.9 ms (p50 10.9 ms) |

The baseline meets all three proposal targets (F1 ≥ 0.68, ≤ 5 MB, p95 ≤ 50 ms). Most of the request latency is the pandas/sklearn preprocessing, not the 22k-parameter MLP, as noted in the proposal.
