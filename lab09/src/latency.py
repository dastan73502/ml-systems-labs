"""Task 2: single-sample latency p50/p95/p99, histogram, cold-start effects.

Run as a fresh process: the model is loaded inside the timed region, so the first call is a
real cold start (lazy initialisation of kernels, weight packing, allocator, caches).
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bench import RESULTS, REPS, SEED, WARMUP, environment, load_student, stats, test_images, time_calls, write_json


def main():
    torch.manual_seed(SEED)
    x = test_images(1)
    t0 = time.perf_counter_ns()
    model = load_student()
    load_ms = (time.perf_counter_ns() - t0) / 1e6

    @torch.no_grad()
    def infer(inp):
        return model(inp)

    warm, meas = time_calls(infer, x, WARMUP, REPS)
    s = stats(meas)
    result = {"env": environment(), "model_load_ms": load_ms, "first_call_ms": warm[0], "warmup_ms": warm,
              "measured_ms": meas, "stats": s}
    write_json("latency.json", result)

    lines = [f"Single-sample latency, distilled student CNN, {result['env']['torch_threads']} threads, "
             f"{WARMUP} warm-up + {REPS} timed calls.", "",
             "| | ms |", "|---|---:|",
             f"| model load (torch.load + build) | {load_ms:.2f} |",
             f"| 1st call (cold) | {warm[0]:.3f} |",
             f"| warm-up calls 2-{WARMUP}, median | {sorted(warm[1:])[len(warm[1:]) // 2]:.3f} |",
             f"| **p50** | **{s['p50']:.3f}** |", f"| **p95** | **{s['p95']:.3f}** |",
             f"| **p99** | **{s['p99']:.3f}** |",
             f"| mean ± std | {s['mean']:.3f} ± {s['std']:.3f} |", f"| min / max | {s['min']:.3f} / {s['max']:.3f} |",
             "", f"Cold-start penalty: 1st call is {warm[0] / s['p50']:.1f}x the steady-state median."]
    (RESULTS / "latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(meas, bins=40, color="C0")
    for q, c in (("p50", "C2"), ("p95", "C1"), ("p99", "C3")):
        axes[0].axvline(s[q], color=c, ls="--", label=f"{q} {s[q]:.3f} ms")
    axes[0].set_xlabel("latency, ms")
    axes[0].set_ylabel("calls")
    axes[0].set_title(f"Steady state, {REPS} calls")
    axes[0].legend()
    seq = warm + meas
    axes[1].plot(range(1, len(seq) + 1), seq, ".-", lw=0.6)
    axes[1].axvspan(0.5, WARMUP + 0.5, color="C3", alpha=0.12, label="warm-up (not in percentiles)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("call number")
    axes[1].set_ylabel("latency, ms (log)")
    axes[1].set_title("Every call in order: cold start")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_hist.png", dpi=120)


if __name__ == "__main__":
    main()
