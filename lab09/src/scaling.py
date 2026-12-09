"""Tasks 3 and 4: throughput vs batch size and speed-up vs CPU thread count."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bench import RESULTS, REPS, SEED, WARMUP, environment, load_student, stats, test_images, time_calls, write_json

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREADS = [1, 2, 4, 8, "max"]


def throughput():
    torch.manual_seed(SEED)
    model = load_student()
    infer = torch.no_grad()(model)
    x_all = test_images(max(BATCHES))
    rows = []
    for b in BATCHES:
        _, meas = time_calls(infer, x_all[:b])
        s = stats(meas)
        rows.append({"batch": b, "samples_per_s": b * len(meas) / (sum(meas) / 1000),
                     "latency_p50_ms": s["p50"], "latency_p95_ms": s["p95"]})
        print(rows[-1], flush=True)
    for i, r in enumerate(rows):
        r["gain_vs_prev"] = r["samples_per_s"] / rows[i - 1]["samples_per_s"] if i else None
    write_json("throughput.json", {"env": environment(), "rows": rows})
    lines = ["| batch | throughput, samples/s | gain vs previous batch | latency p50, ms | latency p95, ms |",
             "|---:|---:|---:|---:|---:|"]
    for r in rows:
        g = f"{r['gain_vs_prev']:.2f}x" if r["gain_vs_prev"] else "–"
        lines.append(f"| {r['batch']} | {r['samples_per_s']:,.0f} | {g} | {r['latency_p50_ms']:.3f} | "
                     f"{r['latency_p95_ms']:.3f} |")
    (RESULTS / "throughput.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(BATCHES, [r["samples_per_s"] for r in rows], "o-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax.set_xlabel("batch size")
    ax.set_ylabel("samples / s")
    ax.set_title(f"Throughput vs batch ({torch.get_num_threads()} threads)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput.png", dpi=120)
    print("\n".join(lines))


def threads():
    torch.manual_seed(SEED)
    model = load_student()
    infer = torch.no_grad()(model)
    n_max = os.cpu_count()
    rows = []
    for t in THREADS:
        n = n_max if t == "max" else t
        torch.set_num_threads(n)
        row = {"threads": f"max ({n_max})" if t == "max" else str(n), "n": n}
        for b in (1, 64):
            _, meas = time_calls(infer, test_images(b))
            row[f"p50_b{b}_ms"] = stats(meas)["p50"]
        rows.append(row)
        print(row, flush=True)
    for r in rows:
        for b in (1, 64):
            r[f"speedup_b{b}"] = rows[0][f"p50_b{b}_ms"] / r[f"p50_b{b}_ms"]
    write_json("threads.json", {"env": environment(), "rows": rows})
    lines = [f"{n_max} logical CPUs available. Latency = p50 of {REPS} calls after {WARMUP} warm-up.", "",
             "| threads | p50 batch 1, ms | speed-up b1 | p50 batch 64, ms | speed-up b64 | ideal |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['threads']} | {r['p50_b1_ms']:.3f} | {r['speedup_b1']:.2f}x | {r['p50_b64_ms']:.2f} | "
                     f"{r['speedup_b64']:.2f}x | {r['n']}x |")
    (RESULTS / "threads.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [r["n"] for r in rows if r["threads"][0] != "m"]
    ax.plot(ns, ns, "k--", label="ideal linear")
    ax.plot(ns, [r["speedup_b64"] for r in rows if r["threads"][0] != "m"], "o-", label="batch 64")
    ax.plot(ns, [r["speedup_b1"] for r in rows if r["threads"][0] != "m"], "s-", label="batch 1")
    ax.axvline(n_max, color="grey", ls=":", label=f"{n_max} cores available")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("torch.set_num_threads")
    ax.set_ylabel("speed-up vs 1 thread")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "threads.png", dpi=120)
    print("\n".join(lines))


if __name__ == "__main__":
    {"throughput": throughput, "threads": threads}[sys.argv[1]]()
