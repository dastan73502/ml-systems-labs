"""Task 5: one table organised by the Ch. 9 efficiency pillars (data, model, compute, energy).

Energy is measured with CodeCarbon around a fixed inference workload (10,000 test images, batch 64,
repeated 3 times). Without RAPL/GPU counters CodeCarbon falls back to a CPU-power model, so the
numbers are estimates and are only comparable to each other.
"""
import logging
import time

import torch
from codecarbon import OfflineEmissionsTracker

from common import RESULTS, load_model, load_tensors, macs, n_nonzero, n_params, read_json, write_json

logging.getLogger("codecarbon").setLevel(logging.ERROR)
N_TRAIN = 55_000


@torch.no_grad()
def inference_energy(model, x, repeats=3, batch=64):
    model.eval()
    for i in range(0, 2000, batch):
        model(x[i:i + batch])
    tracker = OfflineEmissionsTracker(country_iso_code="POL", measure_power_secs=1, save_to_file=False,
                                      log_level="error", tracking_mode="process")
    tracker.start()
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(0, len(x), batch):
            model(x[i:i + batch])
    seconds = time.perf_counter() - t0
    tracker.stop()
    kwh = tracker.final_emissions_data.energy_consumed
    n = repeats * len(x)
    return {"seconds": seconds, "joules_per_1k": kwh * 3.6e6 / n * 1000, "kwh": kwh,
            "cpu_power_w": tracker.final_emissions_data.cpu_power}


def main():
    base = read_json("baseline.json")
    prune = read_json("prune.json")
    dist = read_json("distill.json")
    lat = {r["model"]: r for r in read_json("latency_size.json")}
    x_test, _ = load_tensors()["test"]

    acc = {"baseline": base["test_acc"], "student_plain": dist["student_plain"]["test_acc"],
           "student_distilled": dist["student_distilled"]["test_acc"]}
    for r in prune["unstructured"]:
        if r["scope"] == "global" and r["target_sparsity"] == 0.9:
            acc["pruned_global_90"] = r["acc_after_ft"]
    for r in prune["structured"]:
        if r["filter_ratio"] == 0.5:
            acc["structured_50"] = r["acc_after_ft"]

    base_train_macs = 3 * macs(load_model("baseline"))["dense"] * N_TRAIN * len(base["history"])
    rows = []
    for name, data_note, train_samples in (
        ("baseline", "55k hard labels, 8 epochs", 8 * N_TRAIN),
        ("pruned_global_90", "baseline + 3 fine-tune epochs", 3 * N_TRAIN),
        ("structured_50", "baseline + 3 fine-tune epochs", 3 * N_TRAIN),
        ("student_plain", "55k hard labels, 10 epochs", 10 * N_TRAIN),
        ("student_distilled", "55k hard + teacher soft labels (T=4), 10 epochs", 10 * N_TRAIN),
    ):
        m = load_model(name)
        mc = macs(m)
        # forward + backward ~ 3x forward MACs; extra training on top of the baseline it starts from
        extra_train = 3 * mc["dense"] * train_samples
        if name == "student_distilled":
            extra_train += macs(load_model("baseline"))["dense"] * N_TRAIN  # one teacher pass
        energy = inference_energy(m, x_test)
        size = lat[name]["dense_bytes"] if name in lat else None
        rows.append({
            "model": name, "test_acc": acc[name], "data": data_note,
            "params": n_params(m), "nonzero": n_nonzero(m),
            "size_mb": (size or (n_params(m) * 4)) / 1e6,
            "csr_mb": lat[name]["csr32_bytes"] / 1e6 if name in lat else None,
            "dense_macs": mc["dense"], "nonzero_macs": mc["nonzero"],
            "train_macs": extra_train,
            "lat_b1": lat[name]["lat_dense_b1"] if name in lat else dist[name]["latency_ms_b1"],
            "lat_b64": lat[name]["lat_dense_b64"] if name in lat else dist[name]["latency_ms_b64"],
            **{f"energy_{k}": v for k, v in energy.items()},
        })
        print(rows[-1], flush=True)
    write_json("summary.json", {"rows": rows, "baseline_train_macs": base_train_macs})

    lines = [
        "| | **Data** | **Model** | | | **Compute** | | | | **Energy** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| model (test acc) | training signal | params (non-zero) | size fp32 dense, MB | size CSR, MB | "
        "MACs/sample dense (non-zero) | training MACs | latency b1, ms | latency b64, ms | J per 1k inferences* |",
    ]
    for r in rows:
        csr = f"{r['csr_mb']:.2f}" if r["csr_mb"] else "–"
        lines.append(
            f"| {r['model']} ({r['test_acc']:.4f}) | {r['data']} | {r['params']:,} ({r['nonzero']:,}) | "
            f"{r['size_mb']:.2f} | {csr} | {r['dense_macs'] / 1e6:.2f}M ({r['nonzero_macs'] / 1e6:.2f}M) | "
            f"{r['train_macs'] / 1e12:.2f}T | {r['lat_b1']:.3f} | {r['lat_b64']:.2f} | "
            f"{r['energy_joules_per_1k']:.2f} |")
    lines.append("")
    powers = [r["energy_cpu_power_w"] for r in rows]
    lines.append(f"Training MACs for pruned models are the fine-tune cost on top of the baseline "
                 f"({base_train_macs / 1e12:.2f}T MACs). *CodeCarbon estimate, batch 64, "
                 f"reported CPU power {min(powers):.1f}-{max(powers):.1f} W.")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
