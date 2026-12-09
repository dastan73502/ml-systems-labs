"""Task 5: accuracy vs latency and accuracy vs size for all variants (reads results/ptq.json)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qcommon import RESULTS, read_json

ORDER = ["baseline (fp32)", "pruned: structured 50% (fp32)", "distilled student (fp32)", "baseline + dynamic int8",
         "baseline + static int8", "pruned + static int8", "distilled + static int8"]


def main():
    rows = {r["variant"]: r for r in read_json("ptq.json")["rows"]}
    lines = ["| variant | test acc | size, KB | size vs baseline | latency b1, ms | latency b64, ms | "
             "b64 speed-up |", "|---|---:|---:|---:|---:|---:|---:|"]
    base = rows["baseline (fp32)"]
    for name in ORDER + [n for n in rows if n not in ORDER]:
        r = rows[name]
        lines.append(f"| {name} | {r['test_acc']:.4f} | {r['size_bytes'] / 1024:.0f} | "
                     f"{r['size_bytes'] / base['size_bytes']:.1%} | {r['latency_ms_b1']:.3f} | "
                     f"{r['latency_ms_b64']:.2f} | {base['latency_ms_b64'] / r['latency_ms_b64']:.1f}x |")
    (RESULTS / "variants.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (name, r) in enumerate(rows.items()):
        marker = "s" if "int8" in name else "o"
        for ax, key, scale in ((axes[0], "latency_ms_b1", 1), (axes[1], "latency_ms_b64", 1),
                               (axes[2], "size_bytes", 1 / 1024)):
            ax.scatter(r[key] * scale, r["test_acc"], marker=marker, s=60, color=f"C{i}", label=name)
    for ax, xl in zip(axes, ("latency batch 1, ms", "latency batch 64, ms", "size on disk, KB (log)")):
        ax.set_xlabel(xl)
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
    axes[2].set_xscale("log")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Variants: circles fp32, squares int8")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants.png", dpi=120)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
