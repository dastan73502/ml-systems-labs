# Tensor layout: shape, dtype, stride, contiguity

`a = torch.randn(4096, 4096)` (float32). `a.t()` is a view: same storage, strides swapped, no copy.

| tensor | shape | dtype | stride | contiguous | bytes | shares storage with a |
|---|---|---|---|---|---:|---|
| `a` | [4096, 4096] | torch.float32 | [4096, 1] | True | 67,108,864 |  |
| `a.t()` | [4096, 4096] | torch.float32 | [1, 4096] | False | 67,108,864 | True |
| `a.t().contiguous()` | [4096, 4096] | torch.float32 | [4096, 1] | True | 67,108,864 | False |
| `a[:, ::2]` | [4096, 2048] | torch.float32 | [4096, 2] | False | 33,554,432 | True |
| `a.to(float16)` | [4096, 4096] | torch.float16 | [4096, 1] | True | 33,554,432 |  |
| `a.to(float64)` | [4096, 4096] | torch.float64 | [4096, 1] | True | 134,217,728 |  |

## Cost of non-contiguous inputs (median of 30 runs, ms)

Contiguous input is `a` (row-major), non-contiguous input is `a.t()`.

| operation | contiguous | non-contiguous | slowdown |
|---|---:|---:|---:|
| elementwise x + 1 | 20.959 | 22.016 | 1.05x |
| x * y (same layout) | 22.279 | 22.424 | 1.01x |
| x + y (mixed layout) | 22.473 | 130.415 | 5.80x |
| sum over last dim | 3.272 | 5.182 | 1.58x |
| copy to new tensor (clone) | 20.143 | 23.286 | 1.16x |
| matmul x @ v | 146.526 | 149.295 | 1.02x |
| view(-1) | 0.001 | RuntimeError: view needs compatible strides, use reshape or .contiguous() | |
| reshape(-1) | 0.001 | 58.395 | no-op vs full copy |
| .contiguous() | 0.000 | 55.087 | no-op vs full copy |
