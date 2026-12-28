# Lab 05: Frameworks, autodiff and execution modes

A scalar reverse-mode autodiff engine written from scratch, validated against PyTorch autograd and central differences, used to train a tiny MLP on `make_moons`, followed by a comparison of eager, traced and compiled execution and a measurement of the cost of non-contiguous tensors.

## How to run

```
cd lab05
pip install -r requirements.txt   # separate environment, not the root one
python src/gradcheck.py
python src/train_moons.py
python src/exec_modes.py
python src/contiguity.py
```

| File | Task |
|---|---|
| `src/engine.py` | `Value` node: data, grad, parents, local backward closure; `+ - * / **`, `exp`, `log`, `tanh`, `relu`, `sigmoid`; topological sort and `backward()` |
| `src/nn.py` | `Neuron`, `Layer`, `MLP` on top of `Value`, BCE with logits |
| `src/gradcheck.py` | Engine vs PyTorch autograd (float64) vs central differences; gradient accumulation |
| `src/train_moons.py` | 2-8-8-1 MLP on `make_moons`, engine and the same model in PyTorch |
| `src/exec_modes.py` | Eager vs `torch.jit.trace` vs `torch.compile`: first call and steady-state latency |
| `src/contiguity.py` | Shape, dtype, stride, contiguity; timing of ops on contiguous vs transposed inputs |

All outputs are saved in `results/`. Numbers below are from one run on a 2-thread Linux CPU with PyTorch 2.15.0 and Python 3.13.18 (see `requirements.txt`); absolute times will differ on another machine, the ratios are what matters.

## 1. Computation graph and reverse-mode autodiff

Every operation on a `Value` creates a new node that stores its inputs (`_prev`) and a closure `_backward` that applies the local derivative with the chain rule:

| op | local gradient pushed to inputs |
|---|---|
| `a + b` | `a.grad += out.grad`, `b.grad += out.grad` |
| `a * b` | `a.grad += b * out.grad`, `b.grad += a * out.grad` |
| `a ** k` | `k * a^(k-1) * out.grad` |
| `exp(a)` | `exp(a) * out.grad` |
| `log(a)` | `out.grad / a` |
| `tanh(a)` | `(1 - tanh²a) * out.grad` |
| `relu(a)` | `1[a > 0] * out.grad` |
| `sigmoid(a)` | `s(1 - s) * out.grad` |

`backward()` builds a topological order of the graph with a depth-first search, sets the output gradient to 1 and calls each node's `_backward` in reverse order, so a node is processed only after every node that depends on it. Gradients use `+=`, which is what makes a node that is used several times receive the sum of all its contributions.

## 2. Validation against PyTorch and numerical gradients

Full table: `results/gradcheck.md`.

| check | result |
|---|---|
| Expression using all 9 ops, gradient w.r.t. a, b, c | max abs error vs PyTorch **4.4e-16**, vs central differences **3.6e-10** |
| Same node used three times, `y = a·a + 2a + a` at a = 3 | engine 9.0, PyTorch 9.0, analytic 9.0 |
| Two `backward()` calls without zeroing | 4.0 → 8.0 in both engine and PyTorch |
| 2-8-8-1 MLP, BCE loss on 16 points, all 105 parameters | loss identical to 12 digits; max abs error vs PyTorch **4.2e-17**, vs numeric **1.5e-10** (max relative 9.4e-8) |

The engine matches PyTorch autograd to machine precision. The difference to central differences (~1e-10) is the truncation and rounding error of the finite-difference formula with ε = 1e-6, not an error in the engine. The second accumulation test shows why training loops call `zero_grad()` before each step: without it the gradient of the previous step is added to the new one.

## 3. Training on make_moons

`make_moons(200, noise=0.15)`, 70/30 stratified split, 2-8-8-1 tanh MLP, BCE with logits, full-batch SGD with lr 0.5 decaying linearly to 0.05, 150 epochs. The PyTorch model has the same architecture, loss and optimizer but its own initialisation.

| implementation | final train loss | test accuracy | time per epoch |
|---|---:|---:|---:|
| scalar engine | 0.245 | 0.950 | 627 ms |
| PyTorch | 0.322 | 0.933 | 0.52 ms |

![moons](results/moons.png)

Both reach the same quality; the gap in loss comes from the different initial weights. The cost is very different: one engine step builds **28,668 Python objects** for 105 parameters and walks them one by one, while PyTorch does the same step as about a dozen vectorised kernels. The engine is about **1,200× slower** even though the arithmetic is identical. This is the framework-overhead argument in its extreme form: the work per node is a single float operation, so Python dispatch and graph bookkeeping dominate completely.

## 4. Eager vs traced vs compiled

Full table: `results/exec_modes.md`. Inference with `torch.no_grad()`, median of 200 calls after 20 warm-up calls. "First call" is creating the traced/compiled object plus its first call.

| workload | batch | eager, ms | jit.trace, ms | torch.compile, ms | compile speed-up |
|---|---:|---:|---:|---:|---:|
| MLP 256-512-512-512-10 | 1 | 0.126 | 0.127 | 0.132 | 0.95× |
| MLP 256-512-512-512-10 | 64 | 0.667 | 0.740 | 0.881 | 0.76× |
| MLP 256-512-512-512-10 | 1024 | 7.98 | 7.79 | 6.87 | 1.16× |
| elementwise chain (8 ops) | 1 | 0.053 | 0.047 | 0.017 | 3.09× |
| elementwise chain (8 ops) | 64 | 0.834 | 0.838 | 0.314 | 2.66× |
| elementwise chain (8 ops) | 1024 | 19.3 | 18.6 | 5.50 | 3.51× |

One-time cost: the very first `torch.compile` in the process took **3.9 s** (Inductor start-up and code generation); later compiles of new shapes took 44–121 ms, `jit.trace` 6–552 ms. Outputs of all three modes agree to ≤1.2e-7.

## 5. Tensor representation and contiguity

Full table: `results/contiguity.md`. `a` is a 4096×4096 float32 tensor (64 MiB).

| tensor | stride | contiguous | storage |
|---|---|---|---|
| `a` | (4096, 1) | yes | own |
| `a.t()` | (1, 4096) | no | shared with `a`, no copy |
| `a[:, ::2]` | (4096, 2) | no | shared with `a` |
| `a.t().contiguous()` | (4096, 1) | yes | new 64 MiB copy |

`float16` halves and `float64` doubles the bytes for the same shape.

| operation | contiguous `a`, ms | transposed `a.t()`, ms | slowdown |
|---|---:|---:|---:|
| `x + 1` | 21.0 | 22.0 | 1.05× |
| `x * y`, both transposed | 22.3 | 22.4 | 1.01× |
| `x + y`, mixed layouts | 22.5 | 130.4 | **5.80×** |
| `sum(dim=1)` | 3.27 | 5.18 | **1.58×** |
| `matmul x @ v` | 146.5 | 149.3 | 1.02× |
| `view(-1)` | 0.001 | RuntimeError | — |
| `reshape(-1)` / `.contiguous()` | 0.001 | 58 / 55 | no-op vs full copy |

A transposed tensor is not slow by itself: element-wise ops on a single permuted tensor keep its layout, and matmul passes the transpose flag to BLAS instead of copying. The cost appears when layouts **mix** (one input is read row-wise, the other column-wise, so one of them is accessed with a 16 KiB stride and misses the cache: 5.8×), when a reduction runs **across** the memory order (1.6×), and when an op needs a flat contiguous buffer: `view` fails, while `reshape` and `.contiguous()` silently allocate and copy 64 MiB.

## 6. When compilation helps

- **Helps:** chains of cheap element-wise ops. Eager runs one kernel per op and writes every intermediate to memory; `torch.compile` fuses the chain into one loop that reads the input once. That gave 2.7–3.5× here at every batch size, and 3.1× even at batch 1, because it also removes Python dispatch per op.
- **Helps a little:** large batches of matmul-heavy models (1.16× at batch 1024). The matmuls already run in optimised BLAS in eager mode, so only the bias/GELU glue between them can be fused.
- **Does not help:** small, matmul-dominated models at small batch (0.76–0.95×). There is nothing to fuse, and the compiled wrapper adds guard checks on every call. `jit.trace` is roughly equal to eager on CPU: it removes Python from the forward but does not fuse.
- **Pays only after many calls:** the first compile cost 3.9 s, about 30,000 eager MLP calls at batch 1. Every new input shape or dtype triggers a recompile (the 44–121 ms "first call" rows). Compilation is worth it for long training runs or a serving process with fixed shapes, not for a script that runs a model a few times or with constantly changing shapes.
- **Portability:** `torch.compile` needs a C++ compiler for its CPU backend (MSVC on Windows). Where it is missing, `exec_modes.py` records it as unavailable and `jit.trace` remains the portable option.

## 7. Conclusions

1. A 100-line scalar engine computes the same gradients as PyTorch autograd to machine precision; reverse-mode autodiff is just a topological sort plus local chain-rule closures with gradient accumulation.
2. The engine's 1,200× slowdown on the same math shows that framework performance comes from batching work into tensor kernels, not from the autodiff algorithm.
3. Compilation is a fusion and dispatch optimisation: big wins for memory-bound element-wise chains, little or none for matmul-bound small models, and a one-time cost that must be amortised.
4. Stride and contiguity are part of the tensor's cost model: views are free, but mixed layouts, cross-memory reductions and implicit copies are not.
