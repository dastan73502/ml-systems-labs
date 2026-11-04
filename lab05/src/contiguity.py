import json
import statistics
import time
from pathlib import Path

import torch

RESULTS = Path(__file__).resolve().parents[1] / "results"
N = 4096
REPS = 30


def timed(fn, reps=REPS):
    for _ in range(3):
        fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def describe(name, t):
    return {"tensor": name, "shape": list(t.shape), "dtype": str(t.dtype), "stride": list(t.stride()),
            "contiguous": t.is_contiguous(), "element_size": t.element_size(),
            "nbytes": t.numel() * t.element_size(), "shares_storage": None}


def main():
    RESULTS.mkdir(exist_ok=True)
    torch.manual_seed(0)
    a = torch.randn(N, N)
    at = a.t()
    ac = at.contiguous()
    sl = a[:, ::2]
    tensors = [describe("a", a), describe("a.t()", at), describe("a.t().contiguous()", ac), describe("a[:, ::2]", sl)]
    tensors[1]["shares_storage"] = at.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    tensors[2]["shares_storage"] = ac.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    tensors[3]["shares_storage"] = sl.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    for d in [torch.float16, torch.float64]:
        x = a.to(d)
        tensors.append(describe(f"a.to({str(d).split('.')[-1]})", x))
    b = torch.randn(N, N)
    v = torch.randn(N, 1024)
    ops = [
        ("elementwise x + 1", lambda: a + 1, lambda: at + 1),
        ("x * y (same layout)", lambda: a * b, lambda: at * b.t()),
        ("x + y (mixed layout)", lambda: a + b, lambda: at + b),
        ("sum over last dim", lambda: a.sum(dim=1), lambda: at.sum(dim=1)),
        ("copy to new tensor (clone)", lambda: a.clone(), lambda: at.clone()),
        ("matmul x @ v", lambda: a @ v, lambda: at @ v),
        ("view(-1)", lambda: a.view(-1), None),
        ("reshape(-1)", lambda: a.reshape(-1), lambda: at.reshape(-1)),
        (".contiguous()", lambda: a.contiguous(), lambda: at.contiguous()),
    ]
    rows = []
    for name, fc, fn in ops:
        c = timed(fc)
        if fn is None:
            try:
                at.view(-1)
                note = "works"
            except RuntimeError:
                note = "RuntimeError: view needs compatible strides, use reshape or .contiguous()"
            rows.append({"op": name, "contiguous_ms": c, "non_contiguous_ms": None, "note": note})
            continue
        n = timed(fn)
        rows.append({"op": name, "contiguous_ms": c, "non_contiguous_ms": n, "slowdown": n / c})
    (RESULTS / "contiguity.json").write_text(json.dumps({"tensors": tensors, "ops": rows, "N": N}, indent=2))
    lines = [
        "# Tensor layout: shape, dtype, stride, contiguity",
        "",
        f"`a = torch.randn({N}, {N})` (float32). `a.t()` is a view: same storage, strides swapped, no copy.",
        "",
        "| tensor | shape | dtype | stride | contiguous | bytes | shares storage with a |",
        "|---|---|---|---|---|---:|---|",
    ]
    for t in tensors:
        share = "" if t["shares_storage"] is None else str(t["shares_storage"])
        lines.append(f"| `{t['tensor']}` | {t['shape']} | {t['dtype']} | {t['stride']} | {t['contiguous']} | {t['nbytes']:,} | {share} |")
    lines += [
        "",
        f"## Cost of non-contiguous inputs (median of {REPS} runs, ms)",
        "",
        "Contiguous input is `a` (row-major), non-contiguous input is `a.t()`.",
        "",
        "| operation | contiguous | non-contiguous | slowdown |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["non_contiguous_ms"] is None:
            lines.append(f"| {r['op']} | {r['contiguous_ms']:.3f} | {r['note']} | |")
        else:
            ratio = "no-op vs full copy" if r["contiguous_ms"] < 0.01 else f"{r['slowdown']:.2f}x"
            lines.append(f"| {r['op']} | {r['contiguous_ms']:.3f} | {r['non_contiguous_ms']:.3f} | {ratio} |")
    (RESULTS / "contiguity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
