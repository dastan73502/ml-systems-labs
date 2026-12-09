"""Task 5: roofline-style experiment.

matmul n x n (fp32):      FLOP = 2 n^3,       bytes >= 3 * 4 * n^2  ->  AI = n / 6 FLOP/byte
element-wise c = a + b:   FLOP = N,           bytes  = 3 * 4 * N    ->  AI = 1 / 12 FLOP/byte
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bench import RESULTS, SEED, cpu_name, environment, stats, time_calls, write_json

SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2 ** k for k in (12, 16, 20, 22, 24, 26)]   # 48 KB ... 805 MB touched per call

# Published peak for this machine (see report): Intel Xeon 6 "Granite Rapids" P-core (family 6, model 173),
# 2 vCPUs exposed to this VM at 2.3 GHz, 2 AVX-512 FMA units per core:
#   2 cores x 2.3e9 Hz x 2 FMA units x 16 fp32 lanes x 2 FLOP/FMA = 294.4 GFLOP/s
# Memory: Xeon 6900P socket, 12 channels DDR5-6400 = 12 x 6400e6 x 8 B = 614.4 GB/s (whole socket, shared
# with every other VM on the host; the share available to 2 vCPUs is not published).
PEAK_FLOPS = 2 * 2.3e9 * 2 * 16 * 2
PEAK_BW = 12 * 6400e6 * 8


def bench_matmul(n, threads):
    torch.manual_seed(SEED)
    a, b = torch.randn(n, n), torch.randn(n, n)
    out = torch.empty(n, n)
    reps = max(5, min(100, int(2e10 / (2 * n ** 3))))
    _, t = time_calls(lambda _: torch.mm(a, b, out=out), None, warmup=3, reps=reps)
    s = stats(t)
    flops = 2 * n ** 3 / (s["p50"] / 1000)
    return {"n": n, "reps": reps, "p50_ms": s["p50"], "gflops": flops / 1e9, "ai": n / 6,
            "pct_peak": flops / PEAK_FLOPS, "threads": threads}


def bench_add(n, threads):
    torch.manual_seed(SEED)
    a, b = torch.randn(n), torch.randn(n)
    out = torch.empty(n)
    reps = max(5, min(200, int(2e9 / (12 * n))))
    _, t = time_calls(lambda _: torch.add(a, b, out=out), None, warmup=3, reps=reps)
    s = stats(t)
    bw = 3 * 4 * n / (s["p50"] / 1000)
    return {"N": n, "mbytes": 12 * n / 1e6, "reps": reps, "p50_ms": s["p50"], "gbs": bw / 1e9,
            "gflops": n / (s["p50"] / 1000) / 1e9, "ai": 1 / 12, "pct_peak_bw": bw / PEAK_BW, "threads": threads}


def main():
    threads = os.cpu_count()
    torch.set_num_threads(threads)
    mm = [bench_matmul(n, threads) for n in SIZES]
    add = [bench_add(n, threads) for n in ADD_SIZES]
    for r in mm + add:
        print(r, flush=True)
    measured_bw = max(r["gbs"] for r in add if r["mbytes"] > 600) * 1e9   # DRAM-sized arrays
    ridge_pub = PEAK_FLOPS / PEAK_BW
    ridge_meas = PEAK_FLOPS / measured_bw
    for r in mm:
        r["bound"] = "compute" if r["ai"] > ridge_meas else "memory"
    for r in add:
        r["bound"] = "memory"
    write_json("roofline.json", {"env": environment(), "cpu": cpu_name(), "peak_gflops": PEAK_FLOPS / 1e9,
                                 "peak_bw_gbs_published": PEAK_BW / 1e9, "measured_dram_bw_gbs": measured_bw / 1e9,
                                 "ridge_published": ridge_pub, "ridge_measured_bw": ridge_meas,
                                 "matmul": mm, "add": add})

    lines = [f"Peak compute (derived from published micro-architecture): **{PEAK_FLOPS / 1e9:.1f} GFLOP/s** fp32. "
             f"Published socket memory bandwidth: **{PEAK_BW / 1e9:.0f} GB/s**; best measured on DRAM-sized "
             f"arrays: **{measured_bw / 1e9:.1f} GB/s**.",
             f"Ridge point: {ridge_pub:.2f} FLOP/B with the published socket bandwidth, "
             f"{ridge_meas:.1f} FLOP/B with the bandwidth this VM actually gets.", "",
             "| matmul n | p50, ms | achieved GFLOP/s | % of peak | arithmetic intensity, FLOP/B | bound |",
             "|---:|---:|---:|---:|---:|---|"]
    for r in mm:
        lines.append(f"| {r['n']} | {r['p50_ms']:.3f} | {r['gflops']:.1f} | {r['pct_peak']:.1%} | {r['ai']:.1f} | "
                     f"{r['bound']} |")
    lines += ["", "| add N | bytes moved, MB | p50, ms | achieved GB/s | GFLOP/s | AI, FLOP/B | bound |",
              "|---:|---:|---:|---:|---:|---:|---|"]
    for r in add:
        lines.append(f"| 2^{int(np.log2(r['N']))} | {r['mbytes']:.1f} | {r['p50_ms']:.3f} | {r['gbs']:.1f} | "
                     f"{r['gflops']:.2f} | {r['ai']:.3f} | {r['bound']} |")
    (RESULTS / "roofline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 5))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(PEAK_FLOPS, PEAK_BW * ai) / 1e9, "k-", label="roof: published peak")
    ax.plot(ai, np.minimum(PEAK_FLOPS, measured_bw * ai) / 1e9, "k--", label="roof: measured DRAM bandwidth")
    ax.scatter([r["ai"] for r in mm], [r["gflops"] for r in mm], color="C0", zorder=3, label="matmul n x n")
    for r in mm:
        ax.annotate(str(r["n"]), (r["ai"], r["gflops"]), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.scatter([r["ai"] for r in add], [r["gflops"] for r in add], color="C3", marker="s", zorder=3,
               label="add (N = 2^12 ... 2^26)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity, FLOP / byte")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Roofline, 2 vCPU Xeon 6 (fp32)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=120)


if __name__ == "__main__":
    main()
