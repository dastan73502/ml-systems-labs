# Benchmark protocol (written before any measurement)

Follows the benchmark-component checklist of Reddi Ch. 12.4: problem definition, dataset, model,
metrics, measurement harness, system under test, run rules, and reporting.

## 1. Problem and workload

- **Task:** single-sample image classification inference for Fashion-MNIST (28×28 grayscale, 10 classes).
- **Model under test:** the distilled student CNN from Lab 7 (`lab07/results/models/student_distilled.pt`,
  105,866 parameters, fp32): conv 1→16, pool, conv 16→32, pool, fc 1568→64, fc 64→10. The same weights
  are exported to ONNX in Lab 8 (`lab08/results/models/student_distilled.onnx`) for the runtime comparison.
- **Inputs:** real normalized test images (`ToTensor` + `Normalize(0.2860, 0.3530)`), drawn with seed 42.
  For batch sweeps the first `B` images of that shuffled order are used, so every run sees the same data.
- **Scope:** inference only (forward pass), `model.eval()`, `torch.no_grad()`; preprocessing, data loading
  and Python process start-up are outside the timed region except in the cold-start measurement.

## 2. Metrics

| metric | definition |
|---|---|
| latency | wall time of one forward call, `time.perf_counter_ns()` before and after, reported as p50 / p95 / p99 (nearest-rank) and mean ± std |
| cold start | model load time and the latency of the 1st call after load, reported separately from the steady state |
| throughput | samples / s = batch × reps / total timed time, batch ∈ {1, 2, 4, 8, 16, 32, 64, 128} |
| thread scaling | speed-up = latency(1 thread) / latency(n threads), n ∈ {1, 2, 4, 8, max}, compared with ideal linear n |
| achieved FLOP/s | `2·n³ / t` for an n×n fp32 matmul, n ∈ {128, 256, 512, 1024, 2048} |
| achieved bandwidth | `3·4·N / t` bytes/s for `c = a + b` on N fp32 elements (2 reads + 1 write) |
| energy / carbon | kWh and kg CO₂-eq from CodeCarbon (`OfflineEmissionsTracker`, country POL) |

## 3. Run rules

- **Warm-up:** 10 untimed calls before every measured series (the warm-up calls of the cold-start series are
  recorded but kept out of the percentiles).
- **Repetitions:** 100 timed calls per series. For the runtime comparison the whole series is repeated
  5 times per runtime, alternating PyTorch / ONNX Runtime, to measure run-to-run variation.
- **Seed:** 42 for input selection and `torch.manual_seed`.
- **Threads:** fixed explicitly with `torch.set_num_threads` / `SessionOptions.intra_op_num_threads`
  (default = number of available cores), never left implicit.
- **Controlled conditions:** close other applications, laptop on mains power with a fixed power profile,
  no other benchmark or training job running, same Python process layout for every series.
  Each script runs as its own process, one at a time.
- **No result is dropped.** Outliers are reported (p99, max), not removed.

## 4. System under test (recorded automatically into every result file)

CPU model, physical/logical cores, OS, Python, PyTorch, ONNX Runtime and CodeCarbon versions,
quantization backend, thread count. Hardware peak FLOP/s and memory bandwidth are taken from the
vendor's published specifications and stated with the source.

## 5. Reporting

Every result is a table plus a plot in `results/`, with the raw per-call timings in JSON so that the
percentiles can be recomputed. Comparisons are called a difference only if they exceed the run-to-run
variation measured under the same protocol. Known limitations are stated next to the numbers.

## 6. Known threats to validity (accepted before measuring)

- The measurements run on a cloud VM with 2 vCPUs: other tenants can steal cycles, there is no
  "plugged-in laptop" and no RAPL energy counter, so CodeCarbon falls back to a TDP-based CPU power model.
- Turbo frequency is not under my control; results are valid for this machine and this session.
- Micro-benchmarks (matmul, add) measure what PyTorch's kernels achieve, which is a lower bound on what the
  hardware can do.
