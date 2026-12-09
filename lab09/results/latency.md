Single-sample latency, distilled student CNN, 2 threads, 10 warm-up + 100 timed calls.

| | ms |
|---|---:|
| model load (torch.load + build) | 5.62 |
| 1st call (cold) | 9.603 |
| warm-up calls 2-10, median | 0.214 |
| **p50** | **0.176** |
| **p95** | **0.267** |
| **p99** | **0.329** |
| mean ± std | 0.189 ± 0.039 |
| min / max | 0.145 / 0.333 |

Cold-start penalty: 1st call is 54.6x the steady-state median.
