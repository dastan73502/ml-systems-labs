One training epoch, CNN, batch 128, num_workers=0, 2 intra-op threads, torch 2.15.0+cu132.
Wall time of the profiled epoch: 151.07 s (profiler overhead included).

| Phase | torch.profiler CPU time, s | share | perf_counter wall, s | share |
|---|---:|---:|---:|---:|
| data_loading | 5.71 | 42.2% | 5.71 | 42.1% |
| forward | 4.25 | 31.4% | 4.26 | 31.4% |
| backward | 3.28 | 24.2% | 3.29 | 24.3% |
| optimizer_step | 0.30 | 2.2% | 0.31 | 2.3% |
| **total** | 13.54 | 100% | 13.58 | 100% |
