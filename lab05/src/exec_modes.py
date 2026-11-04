import json
import platform
import statistics
import time
from pathlib import Path

import torch

RESULTS = Path(__file__).resolve().parents[1] / "results"
BATCHES = [1, 64, 1024]
WARMUP = 20
REPS = 200


def make_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(256, 512), torch.nn.GELU(),
        torch.nn.Linear(512, 512), torch.nn.GELU(),
        torch.nn.Linear(512, 512), torch.nn.GELU(),
        torch.nn.Linear(512, 10),
    ).eval()


def fused_fn(x):
    y = x * 1.5 + 0.5
    y = torch.sin(y) * torch.cos(y)
    y = torch.relu(y - 0.1) + torch.sigmoid(y)
    return (y * y).mean(dim=-1)


def build(mode, fn, x):
    if mode == "eager":
        return fn
    if mode == "jit.trace":
        with torch.no_grad():
            return torch.jit.trace(fn, x)
    torch._dynamo.reset()
    return torch.compile(fn)


def first_call_ms(mode, fn, x):
    start = time.perf_counter()
    f = build(mode, fn, x)
    with torch.no_grad():
        f(x)
    return f, 1000 * (time.perf_counter() - start)


def steady_ms(fn, x, reps=REPS):
    with torch.no_grad():
        for _ in range(WARMUP):
            fn(x)
        times = []
        for _ in range(reps):
            start = time.perf_counter()
            fn(x)
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def bench(name, fn, shape_of):
    rows = []
    for b in BATCHES:
        x = torch.randn(*shape_of(b))
        with torch.no_grad():
            ref = fn(x)
        for mode in ["eager", "jit.trace", "torch.compile"]:
            try:
                f, first = first_call_ms(mode, fn, x)
            except Exception as e:
                rows.append({"workload": name, "batch": b, "mode": mode, "note": f"unavailable: {type(e).__name__}"})
                continue
            with torch.no_grad():
                err = (f(x) - ref).abs().max().item()
            rows.append({"workload": name, "batch": b, "mode": mode, "first_call_ms": first, "steady_ms": steady_ms(f, x), "max_abs_diff": err})
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    model = make_model()
    rows = bench("MLP 256-512-512-512-10", model, lambda b: (b, 256))
    rows += bench("elementwise chain", fused_fn, lambda b: (b, 4096))
    env = {"torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(), "threads": torch.get_num_threads()}
    (RESULTS / "exec_modes.json").write_text(json.dumps({"env": env, "rows": rows}, indent=2))
    lines = [
        "# Eager vs traced vs compiled",
        "",
        f"PyTorch {env['torch']}, Python {env['python']}, {env['platform']}, {env['threads']} CPU threads. Inference with `torch.no_grad()`. Steady time is the median of {REPS} calls after {WARMUP} warm-up calls; first call is creation of the object plus its first call, so for `jit.trace` it includes tracing and for `torch.compile` graph capture and code generation (Dynamo cache reset before each one).",
        "",
        "| workload | batch | mode | first call, ms | steady, ms | speed-up vs eager | max abs diff |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        if "note" in r:
            lines.append(f"| {r['workload']} | {r['batch']} | {r['mode']} | {r['note']} | | | |")
            continue
        base = next(x for x in rows if x["workload"] == r["workload"] and x["batch"] == r["batch"] and x["mode"] == "eager")
        lines.append(f"| {r['workload']} | {r['batch']} | {r['mode']} | {r['first_call_ms']:.1f} | {r['steady_ms']:.4f} | {base['steady_ms'] / r['steady_ms']:.2f}x | {r['max_abs_diff']:.1e} |")
    (RESULTS / "exec_modes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
