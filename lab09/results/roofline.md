Peak compute (derived from published micro-architecture): **294.4 GFLOP/s** fp32. Published socket memory bandwidth: **614 GB/s**; best measured on DRAM-sized arrays: **21.4 GB/s**.
Ridge point: 0.48 FLOP/B with the published socket bandwidth, 13.8 FLOP/B with the bandwidth this VM actually gets.

| matmul n | p50, ms | achieved GFLOP/s | % of peak | arithmetic intensity, FLOP/B | bound |
|---:|---:|---:|---:|---:|---|
| 128 | 0.026 | 162.1 | 55.1% | 21.3 | compute |
| 256 | 0.126 | 265.3 | 90.1% | 42.7 | compute |
| 512 | 1.011 | 265.6 | 90.2% | 85.3 | compute |
| 1024 | 11.322 | 189.7 | 64.4% | 170.7 | compute |
| 2048 | 52.305 | 328.5 | 111.6% | 341.3 | compute |

| add N | bytes moved, MB | p50, ms | achieved GB/s | GFLOP/s | AI, FLOP/B | bound |
|---:|---:|---:|---:|---:|---:|---|
| 2^12 | 0.0 | 0.001 | 39.5 | 3.29 | 0.083 | memory |
| 2^16 | 0.8 | 0.006 | 141.2 | 11.77 | 0.083 | memory |
| 2^20 | 12.6 | 0.272 | 46.3 | 3.85 | 0.083 | memory |
| 2^22 | 50.3 | 1.008 | 49.9 | 4.16 | 0.083 | memory |
| 2^24 | 201.3 | 8.885 | 22.7 | 1.89 | 0.083 | memory |
| 2^26 | 805.3 | 37.627 | 21.4 | 1.78 | 0.083 | memory |
