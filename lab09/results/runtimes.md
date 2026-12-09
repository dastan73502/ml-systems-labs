5 interleaved series per runtime, each 10 warm-up + 100 timed calls, 2 threads.

| batch | runtime | p50 of each series, ms | mean ± std of p50 | mean p95, ms |
|---:|---|---|---:|---:|
| 1 | pytorch | 0.152, 0.174, 0.209, 0.241, 0.155 | 0.186 ± 0.038 | 0.454 |
| 1 | onnxruntime | 0.027, 0.050, 0.039, 0.056, 0.026 | 0.039 ± 0.013 | 0.080 |
| 64 | pytorch | 6.354, 5.602, 3.970, 4.112, 3.914 | 4.790 ± 1.119 | 5.627 |
| 64 | onnxruntime | 0.981, 1.082, 0.888, 0.799, 1.030 | 0.956 ± 0.113 | 1.256 |

| batch | PyTorch − ORT, ms | speed-up of faster | largest run-to-run range, ms | ranges overlap? | Welch p | exceeds run-to-run variation? |
|---:|---:|---:|---:|---|---:|---|
| 1 | +0.147 | 4.72x (onnxruntime) | 0.089 | no | 4.8e-04 | yes |
| 64 | +3.834 | 5.01x (onnxruntime) | 2.441 | no | 1.5e-03 | yes |
