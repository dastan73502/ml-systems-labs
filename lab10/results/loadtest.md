Locust 30s per level, closed loop (no wait time), 1 uvicorn worker, ORT 1 thread, client and server on the same 2-vCPU machine.

| users | requests | failures | req/s | p50, ms | p95, ms | p99, ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14,297 | 0 | 476 | 2 | 2 | 3 |
| 10 | 17,749 | 0 | 591 | 16 | 25 | 30 |
| 50 | 17,665 | 0 | 588 | 83 | 120 | 140 |
| 100 | 17,822 | 0 | 594 | 170 | 220 | 260 |

| where measured | p50, ms | p95, ms |
|---|---:|---:|
| Lab 9 offline, ONNX Runtime batch 1 | 0.039 | 0.080 |
| inside the service (validation + ONNX), all load levels | 0.644 | 4.534 |
| Locust client, 1 user | 2 | 2 |
