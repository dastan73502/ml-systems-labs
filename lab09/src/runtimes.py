"""Task 7: PyTorch vs ONNX Runtime under the same protocol.

Each runtime gets 5 independent series of (10 warm-up + 100 timed) single-sample calls, interleaved
PT, ORT, PT, ORT, ... so slow drifts of the machine hit both. The run-to-run variation of the
series medians is compared with the difference between the runtimes.
"""
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from scipy import stats as sstats

from bench import MODEL_ONNX, RESULTS, SEED, environment, load_student, stats, test_images, time_calls, write_json

SERIES = 5


def main():
    torch.manual_seed(SEED)
    model = load_student()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = torch.get_num_threads()
    sess = ort.InferenceSession(str(MODEL_ONNX), opts, providers=["CPUExecutionProvider"])
    results = {}
    for batch in (1, 64):
        x = test_images(batch)
        xn = x.numpy()
        with torch.no_grad():
            assert np.abs(model(x).numpy() - sess.run(None, {"image": xn})[0]).max() < 1e-4
        pt_fn = torch.no_grad()(lambda inp: model(inp))
        ort_fn = lambda inp: sess.run(None, {"image": inp})   # noqa: E731
        series = {"pytorch": [], "onnxruntime": []}
        raw = {"pytorch": [], "onnxruntime": []}
        for _ in range(SERIES):
            for name, fn, inp in (("pytorch", pt_fn, x), ("onnxruntime", ort_fn, xn)):
                _, meas = time_calls(fn, inp)
                series[name].append(stats(meas))
                raw[name] += meas
        med = {k: [s["p50"] for s in v] for k, v in series.items()}
        pt, ox = med["pytorch"], med["onnxruntime"]
        diff = statistics.mean(pt) - statistics.mean(ox)
        spread = max(max(pt) - min(pt), max(ox) - min(ox))
        t = sstats.ttest_ind(pt, ox, equal_var=False)
        results[f"b{batch}"] = {
            "series_p50_ms": med, "series_p95_ms": {k: [s["p95"] for s in v] for k, v in series.items()},
            "mean_of_p50": {"pytorch": statistics.mean(pt), "onnxruntime": statistics.mean(ox)},
            "std_of_p50": {"pytorch": statistics.stdev(pt), "onnxruntime": statistics.stdev(ox)},
            "difference_ms": diff, "max_run_to_run_range_ms": spread, "welch_t": t.statistic, "welch_p": t.pvalue,
            "non_overlapping": max(pt) < min(ox) or max(ox) < min(pt),
            "exceeds_variation": abs(diff) > spread and (max(pt) < min(ox) or max(ox) < min(pt)),
            "raw_ms": raw,
        }
        print({k: v for k, v in results[f"b{batch}"].items() if k != "raw_ms"}, flush=True)
    write_json("runtimes.json", {"env": environment(), "series": SERIES, **results})

    lines = [f"{SERIES} interleaved series per runtime, each 10 warm-up + 100 timed calls, "
             f"{torch.get_num_threads()} threads.", "",
             "| batch | runtime | p50 of each series, ms | mean ± std of p50 | mean p95, ms |",
             "|---:|---|---|---:|---:|"]
    for b in ("b1", "b64"):
        r = results[b]
        for k in ("pytorch", "onnxruntime"):
            lines.append(f"| {b[1:]} | {k} | {', '.join(f'{v:.3f}' for v in r['series_p50_ms'][k])} | "
                         f"{r['mean_of_p50'][k]:.3f} ± {r['std_of_p50'][k]:.3f} | "
                         f"{statistics.mean(r['series_p95_ms'][k]):.3f} |")
    lines += ["", "| batch | PyTorch − ORT, ms | speed-up of faster | largest run-to-run range, ms | "
              "ranges overlap? | Welch p | exceeds run-to-run variation? |", "|---:|---:|---:|---:|---|---:|---|"]
    for b in ("b1", "b64"):
        r = results[b]
        m = r["mean_of_p50"]
        lines.append(f"| {b[1:]} | {r['difference_ms']:+.3f} | {max(m.values()) / min(m.values()):.2f}x "
                     f"({min(m, key=m.get)}) | {r['max_run_to_run_range_ms']:.3f} | "
                     f"{'no' if r['non_overlapping'] else 'yes'} | {r['welch_p']:.1e} | "
                     f"{'yes' if r['exceeds_variation'] else 'no'} |")
    (RESULTS / "runtimes.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, b in zip(axes, ("b1", "b64")):
        data = [results[b]["raw_ms"]["pytorch"], results[b]["raw_ms"]["onnxruntime"]]
        ax.boxplot(data, showfliers=True)
        ax.set_xticks([1, 2], ["PyTorch", "ONNX Runtime"])
        ax.set_ylabel("latency, ms")
        ax.set_title(f"batch {b[1:]}: {SERIES} x 100 calls each")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "runtimes.png", dpi=120)


if __name__ == "__main__":
    main()
