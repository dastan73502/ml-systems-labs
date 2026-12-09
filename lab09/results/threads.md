2 logical CPUs available. Latency = p50 of 100 calls after 10 warm-up.

| threads | p50 batch 1, ms | speed-up b1 | p50 batch 64, ms | speed-up b64 | ideal |
|---|---:|---:|---:|---:|---:|
| 1 | 0.193 | 1.00x | 6.65 | 1.00x | 1x |
| 2 | 0.150 | 1.29x | 5.01 | 1.33x | 2x |
| 4 | 0.500 | 0.39x | 5.81 | 1.14x | 4x |
| 8 | 0.478 | 0.40x | 11.96 | 0.56x | 8x |
| max (2) | 0.148 | 1.31x | 5.05 | 1.32x | 2x |
