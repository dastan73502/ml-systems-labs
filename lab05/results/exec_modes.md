# Eager vs traced vs compiled

PyTorch 2.15.0+cu132, Python 3.13.18, Linux-6.18.44-fc-v233-x86_64-with-glibc2.39, 2 CPU threads. Inference with `torch.no_grad()`. Steady time is the median of 200 calls after 20 warm-up calls; first call is creation of the object plus its first call, so for `jit.trace` it includes tracing and for `torch.compile` graph capture and code generation (Dynamo cache reset before each one).

| workload | batch | mode | first call, ms | steady, ms | speed-up vs eager | max abs diff |
|---|---:|---|---:|---:|---:|---:|
| MLP 256-512-512-512-10 | 1 | eager | 0.2 | 0.1256 | 1.00x | 0.0e+00 |
| MLP 256-512-512-512-10 | 1 | jit.trace | 551.8 | 0.1268 | 0.99x | 0.0e+00 |
| MLP 256-512-512-512-10 | 1 | torch.compile | 3904.0 | 0.1318 | 0.95x | 7.5e-09 |
| MLP 256-512-512-512-10 | 64 | eager | 0.7 | 0.6666 | 1.00x | 0.0e+00 |
| MLP 256-512-512-512-10 | 64 | jit.trace | 31.6 | 0.7400 | 0.90x | 0.0e+00 |
| MLP 256-512-512-512-10 | 64 | torch.compile | 91.2 | 0.8808 | 0.76x | 3.1e-08 |
| MLP 256-512-512-512-10 | 1024 | eager | 6.5 | 7.9839 | 1.00x | 0.0e+00 |
| MLP 256-512-512-512-10 | 1024 | jit.trace | 90.4 | 7.7945 | 1.02x | 0.0e+00 |
| MLP 256-512-512-512-10 | 1024 | torch.compile | 120.8 | 6.8694 | 1.16x | 4.5e-08 |
| elementwise chain | 1 | eager | 0.1 | 0.0530 | 1.00x | 0.0e+00 |
| elementwise chain | 1 | jit.trace | 5.6 | 0.0467 | 1.13x | 0.0e+00 |
| elementwise chain | 1 | torch.compile | 48.7 | 0.0172 | 3.09x | 0.0e+00 |
| elementwise chain | 64 | eager | 1.3 | 0.8341 | 1.00x | 0.0e+00 |
| elementwise chain | 64 | jit.trace | 12.1 | 0.8378 | 1.00x | 0.0e+00 |
| elementwise chain | 64 | torch.compile | 43.8 | 0.3135 | 2.66x | 1.2e-07 |
| elementwise chain | 1024 | eager | 21.7 | 19.3091 | 1.00x | 0.0e+00 |
| elementwise chain | 1024 | jit.trace | 150.0 | 18.6342 | 1.04x | 0.0e+00 |
| elementwise chain | 1024 | torch.compile | 47.0 | 5.4988 | 3.51x | 1.2e-07 |
