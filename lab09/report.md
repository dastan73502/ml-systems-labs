# Lab 09: Benchmarking and acceleration concepts

A controlled benchmark of single-sample inference for the Fashion-MNIST CNN, run according to a protocol written before any measurement. Plus a roofline experiment, energy and carbon estimates, and a PyTorch vs ONNX Runtime comparison judged against run-to-run variation.

## How to run

```
cd lab09
python src/latency.py              # 2  (run as a fresh process: includes the cold start)
python src/scaling.py throughput   # 3
python src/scaling.py threads      # 4
python src/roofline.py             # 5
python src/energy.py               # 6
python src/runtimes.py             # 7
```

Each script runs alone, one after the other, as the protocol requires. Raw per-call timings are stored in the JSON files in `results/`.

## 1. Protocol

[`protocol.md`](protocol.md) was written and committed before measuring. It follows the Ch. 12.4 benchmark components:

| component | choice |
|---|---|
| workload | single-sample inference, Fashion-MNIST, real normalized test images selected with seed 42 |
| model | distilled student CNN from Lab 7 (105,866 parameters, fp32), the Lab 8 final model; same weights as ONNX for task 7 |
| metrics | latency p50/p95/p99 (nearest rank), throughput (samples/s), speed-up vs threads, achieved FLOP/s and GB/s, energy (kWh) and carbon (g CO₂-eq) |
| run rules | 10 warm-up + 100 timed calls, `perf_counter_ns`, `eval()` + `no_grad()`, threads set explicitly, seed 42, outliers kept |
| controlled conditions | no other job running, one script at a time, same process layout; on a laptop: apps closed, mains power, fixed power profile |
| system under test | recorded in every result file: CPU, cores, OS, Python, PyTorch 2.15, ONNX Runtime 1.29 |

The system under test is a cloud VM: Intel Xeon 6 "Granite Rapids" (family 6, model 173, AVX-512 + AMX, 504 MB L3), **2 vCPUs** at 2.3 GHz (base clock as reported), 7 GB RAM, Linux. The protocol lists the threats this brings before measuring: noisy neighbours, no control of turbo frequency, no RAPL energy counter, and "plugged in" does not apply.

## 2. Single-sample latency

![latency](results/latency_hist.png)

| | ms |
|---|---:|
| model load (`torch.load` + build) | 5.62 |
| **1st call (cold)** | **9.60** |
| warm-up calls 2-10, median | 0.214 |
| **p50** | **0.176** |
| **p95** | **0.267** |
| **p99** | **0.329** |
| mean ± std | 0.189 ± 0.039 |
| min / max | 0.145 / 0.333 |

**Cold start:** the first call takes 9.6 ms, **55x the steady-state median**. During the first call, oneDNN selects and JIT-compiles convolution kernels for this shape and ISA (AVX-512) and re-packs weights into its blocked layout. The caching allocator also grabs its first memory blocks, and code and weights are not yet in the CPU caches. Calls 2-10 are already close to steady state (0.21 ms). Without warm-up, a 100-call mean would be inflated by ~0.1 ms by this single call, and p99 would be the cold start. A service therefore has to send one dummy request at start-up (Lab 10 loads the model once in the lifespan hook).

The steady-state distribution has a right tail: p99 is 1.9x p50. The tail comes from OS scheduling and other VM tenants, which is why the protocol reports percentiles and not just the mean.

## 3. Throughput vs batch size

![throughput](results/throughput.png)

| batch | throughput, samples/s | gain vs previous | latency p50, ms |
|---:|---:|---:|---:|
| 1 | 5,945 | – | 0.156 |
| 2 | 5,836 | 0.98x | 0.332 |
| 4 | 7,237 | 1.24x | 0.525 |
| 8 | 9,258 | 1.28x | 0.829 |
| 16 | 10,827 | 1.17x | 1.478 |
| 32 | 14,088 | 1.30x | 2.115 |
| 64 | **14,867** | 1.06x | 4.249 |
| 128 | 13,965 | 0.94x | 9.576 |

**Throughput stops improving at batch 32-64** (2.5x over batch 1) and falls slightly at 128. Small batches are dominated by fixed per-call overhead (Python dispatch, kernel selection, ~0.1 ms per call), which larger batches amortise. Once the call is long enough (≥ 2 ms), both cores are busy with arithmetic, and more samples per call only add proportional work. At 128 the activations (16×28×28 floats × 128 = 6.4 MB per conv output) no longer fit in the 2 MB-per-core L2, so the batch spills to L3/DRAM. Latency per call grows linearly with batch, so beyond 32 a larger batch only adds queueing time.

## 4. Thread scaling

![threads](results/threads.png)

| `torch.set_num_threads` | p50 batch 1, ms | speed-up | p50 batch 64, ms | speed-up | ideal |
|---|---:|---:|---:|---:|---:|
| 1 | 0.193 | 1.00x | 6.65 | 1.00x | 1x |
| 2 | 0.150 | 1.29x | 5.01 | **1.33x** | 2x |
| 4 | 0.500 | 0.39x | 5.81 | 1.14x | 4x |
| 8 | 0.478 | 0.40x | 11.96 | 0.56x | 8x |
| max (2) | 0.148 | 1.31x | 5.05 | 1.32x | 2x |

- Only 2 cores exist, so the ideal stops at 2x. Two threads give 1.3x, not 2x. The parallel part of the forward pass (convolution/GEMM split across threads) is only part of the time. Pooling, ReLU, the small fc2, Python dispatch and the synchronisation at the end of each parallel region run serially (Amdahl: 1.33x with 2 threads ⇒ ~50% of the time is parallel).
- **Oversubscription hurts**: with 4 or 8 threads on 2 cores, threads are time-sliced. Every parallel region waits for its slowest, descheduled thread, so batch-1 latency becomes 2.6x *worse* than single-threaded, and batch 64 with 8 threads is 1.8x worse.
- Batch 1 scales no better than batch 64 here: one image has too little work to split. For latency-critical single requests on a server, the usual choice is 1 thread per request and parallelism across requests (Lab 10 runs ONNX Runtime with 1 thread).

## 5. Roofline-style experiment

![roofline](results/roofline.png)

**Peaks.** fp32 compute (from the published micro-architecture: 2 AVX-512 FMA units per core) = 2 cores × 2.3 GHz × 2 FMA units × 16 lanes × 2 FLOP = **294.4 GFLOP/s**. Memory: the Xeon 6900P socket has 12 channels of DDR5-6400 = **614 GB/s**, shared by every VM on the host. Best achieved on DRAM-sized arrays here: **21.4 GB/s**.

Ridge point = peak compute / bandwidth: 0.48 FLOP/B with the published socket bandwidth, **13.8 FLOP/B with the bandwidth this VM actually gets**. The second value is the one used for classification.

| matmul n | p50 | achieved GFLOP/s | % of 294 GFLOP/s | arithmetic intensity, FLOP/B | bound |
|---:|---:|---:|---:|---:|---|
| 128 | 0.026 ms | 162 | 55% | 21 | compute (near the ridge) |
| 256 | 0.126 ms | 265 | 90% | 43 | compute |
| 512 | 1.01 ms | 266 | 90% | 85 | compute |
| 1024 | 11.3 ms | 190 | 64% | 171 | compute |
| 2048 | 52.3 ms | 329 | 112% | 341 | compute |

| add, N | bytes moved | achieved GB/s | GFLOP/s | AI, FLOP/B | bound |
|---:|---:|---:|---:|---:|---|
| 2^12 | 49 KB | 39.5 | 3.3 | 0.083 | memory (call overhead dominates) |
| 2^16 | 0.8 MB | **141** | 11.8 | 0.083 | memory, L2-resident |
| 2^20 | 12.6 MB | 46.3 | 3.9 | 0.083 | memory, L3 |
| 2^22 | 50 MB | 49.9 | 4.2 | 0.083 | memory, L3 |
| 2^24 | 201 MB | 22.7 | 1.9 | 0.083 | memory, DRAM |
| 2^26 | 805 MB | **21.4** | 1.8 | 0.083 | memory, DRAM |

- **matmul is compute-bound** at every size: AI = n/6 is above the 13.8 FLOP/B ridge even at n = 128. From n = 256 it reaches 90% of peak. n = 128 is too small to amortise thread start-up and packing (0.026 ms per call). The dip at 1024 is reproducible in this run: 1024×1024 fp32 matrices (4 MB each) are a size where the GEMM blocking conflicts with the 2 MB L2 (power-of-two strides cause cache-set conflicts).
- **n = 2048 reaches 112% of the "peak"**: the peak assumes the 2.3 GHz base clock, but the cores run at turbo frequency under load. At a typical all-core turbo of ~3 GHz the peak would be ~384 GFLOP/s (86%). A published peak is only as good as its frequency assumption.
- **Element-wise add is memory-bound** at every size: AI = 1/12 FLOP/B, two orders of magnitude below the ridge, and it never gets above 12 GFLOP/s (4% of peak). Its speed is set by where the data lives: L2 141 GB/s → L3 ~48 GB/s → DRAM 21 GB/s. The VM's 2 cores get only ~3.5% of the socket's DRAM bandwidth. The memory roof is set by the share of the machine you get, not by the datasheet.
- **Consequence for the CNN:** pooling, ReLU and the normalisation are add-like (AI < 1) and memory-bound. That is why `max_pool2d` was the most expensive operator in the Lab 6 profile, and why unstructured pruning of a dense layer did not speed it up in Lab 7.

## 6. Energy and carbon (CodeCarbon)

`OfflineEmissionsTracker(country_iso_code="POL")`, process mode, sampled every second.

| run | what | time | energy | CO₂-eq | per sample |
|---|---|---:|---:|---:|---:|
| training | student CNN, 2 epochs (110k samples), batch 128, Adam | 15.7 s | 0.076 Wh | 0.045 g | 2.5 mJ, 0.4 µg |
| inference | 10,000 test images, batch 1 | 1.6 s | 0.008 Wh | 0.005 g | 2.9 mJ, 0.5 µg |
| inference | 10,000 test images, batch 64 | 0.7 s | 0.004 Wh | 0.002 g | 1.3 mJ, 0.2 µg |

Assumptions used by CodeCarbon here: CPU power 7.2 W, RAM power 10 W, Polish grid 589 g CO₂/kWh.

One training sample (forward + backward) costs about as much energy as one single-sample inference. Batch-1 inference wastes energy on per-call overhead; batching halves energy per image. A single training run is cheap, but a deployed model serving millions of requests per day passes it within hours. This is the Ch. 18.3.4 argument that inference often dominates the lifetime footprint.

**Why these are estimates, not measurements:**

1. There is no hardware energy counter in the VM (no Intel RAPL in `/sys/class/powercap`, no GPU). CodeCarbon falls back to a model: an assumed CPU power (TDP-based, scaled by this process's CPU share), so energy is effectively **time × constant power**, not measured power.
2. RAM power is a fixed rule-of-thumb value (10 W here), larger than the CPU share itself, and not measured.
3. Idle power, the rest of the server, cooling and the data-centre PUE (≈ 1.1-1.6) are not included.
4. Carbon = energy × an **annual average** grid intensity for Poland. The real marginal intensity depends on the hour and on the provider's actual electricity contract (renewables purchasing).
5. Runs of 1-16 s with 1 s sampling have large relative error.
6. Embodied carbon of manufacturing the hardware is ignored.

The numbers are useful for comparing variants on the same machine (e.g. batch 1 vs 64), not as absolute footprints.

## 7. PyTorch vs ONNX Runtime

Same protocol for both: same model weights, same inputs, 2 intra-op threads, 10 warm-up + 100 timed calls. This was repeated as **5 independent series per runtime, interleaved** PT, ORT, PT, ORT, ... so that slow drift of the machine affects both. Outputs were checked to agree within 1e-4 before timing.

![runtimes](results/runtimes.png)

| batch | runtime | p50 of each series, ms | mean ± std of p50 | mean p95 |
|---:|---|---|---:|---:|
| 1 | PyTorch | 0.152, 0.174, 0.209, 0.241, 0.155 | 0.186 ± 0.038 | 0.454 |
| 1 | ONNX Runtime | 0.027, 0.050, 0.039, 0.056, 0.026 | **0.039 ± 0.013** | 0.080 |
| 64 | PyTorch | 6.354, 5.602, 3.970, 4.112, 3.914 | 4.79 ± 1.12 | 5.63 |
| 64 | ONNX Runtime | 0.981, 1.082, 0.888, 0.799, 1.030 | **0.956 ± 0.113** | 1.256 |

| batch | difference | speed-up | largest run-to-run range | do the series ranges overlap? | Welch t-test p | exceeds run-to-run variation? |
|---:|---:|---:|---:|---|---:|---|
| 1 | 0.147 ms | **4.7x** (ORT) | 0.089 ms | no | 4.8e-4 | **yes** |
| 64 | 3.83 ms | **5.0x** (ORT) | 2.44 ms | no | 1.5e-3 | **yes** |

The run-to-run variation is large: PyTorch's batch-64 median moves between 3.9 and 6.4 ms from one series to the next on this shared VM. That is exactly why a single run would not be enough. Even so, the slowest ONNX Runtime series is faster than the fastest PyTorch series at both batch sizes. The difference is larger than the largest run-to-run range, and a Welch t-test on the 5 series medians gives p < 0.002. **The difference is real for this model on this machine.** The reasons are graph-level optimisation (Conv+ReLU fusion, constant folding), no per-operator Python dispatch, and a pre-planned memory arena. For a model whose forward pass takes ~0.1 ms, PyTorch's per-operator overhead is most of the time. For a large model the gap would shrink, because both runtimes call similar oneDNN/MLAS kernels.
