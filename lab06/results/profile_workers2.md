One training epoch, CNN, batch 128, num_workers=2, 2 intra-op threads, torch 2.15.0+cu132.
Wall time of the profiled epoch: 25.59 s (profiler overhead included).

| Phase | torch.profiler CPU time, s | share | perf_counter wall, s | share |
|---|---:|---:|---:|---:|
| data_loading | 1.29 | 6.7% | 1.36 | 7.0% |
| forward | 11.36 | 58.8% | 11.38 | 58.5% |
| backward | 6.16 | 31.9% | 6.18 | 31.8% |
| optimizer_step | 0.51 | 2.7% | 0.52 | 2.7% |
| **total** | 19.33 | 100% | 19.43 | 100% |
