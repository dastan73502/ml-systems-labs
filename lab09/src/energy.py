"""Task 6: energy and carbon of one training run and one inference run with CodeCarbon."""
import logging
import time

import torch
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker

from bench import RESULTS, SEED, environment, load_student, test_images, write_json

logging.getLogger("codecarbon").setLevel(logging.ERROR)


def tracked(name, fn):
    tracker = OfflineEmissionsTracker(project_name=name, country_iso_code="POL", measure_power_secs=1,
                                      save_to_file=False, log_level="error", tracking_mode="process")
    tracker.start()
    t0 = time.perf_counter()
    extra = fn()
    secs = time.perf_counter() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    row = {"run": name, "seconds": secs, "energy_kwh": d.energy_consumed, "cpu_energy_kwh": d.cpu_energy,
           "ram_energy_kwh": d.ram_energy, "co2_kg": d.emissions, "cpu_power_w": d.cpu_power,
           "ram_power_w": d.ram_power, "carbon_intensity_g_per_kwh": d.emissions / d.energy_consumed * 1000
           if d.energy_consumed else None, "cpu_model": d.cpu_model, **(extra or {})}
    print(row, flush=True)
    return row


def training_run():
    """One training run = the Lab 7 student CNN from scratch, 2 epochs on the 55k training images."""
    import sys
    from bench import ROOT
    sys.path.insert(0, str(ROOT / "lab07" / "src"))
    from common import loaders, seed_everything, small_cnn
    seed_everything(SEED)
    model = small_cnn()
    train_loader, _, _ = loaders()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = 0
    for _ in range(2):
        for x, y in train_loader:
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
            n += len(y)
    return {"samples": n, "description": "student CNN, 2 epochs, batch 128, Adam"}


def inference_run(batch):
    model = load_student()
    x = test_images()

    @torch.no_grad()
    def run():
        for i in range(0, len(x), batch):
            model(x[i:i + batch])
        return {"samples": len(x), "description": f"10,000 test images, batch {batch}"}
    return run


def main():
    rows = [tracked("training", training_run),
            tracked("inference_b1", inference_run(1)),
            tracked("inference_b64", inference_run(64))]
    for r in rows:
        r["joules_per_sample"] = r["energy_kwh"] * 3.6e6 / r["samples"]
        r["mg_co2_per_sample"] = r["co2_kg"] * 1e6 / r["samples"]
    write_json("energy.json", {"env": environment(), "rows": rows})
    lines = [f"CodeCarbon `OfflineEmissionsTracker(country_iso_code='POL')`, CPU model reported by CodeCarbon: "
             f"{rows[0]['cpu_model']}. CPU power used by the estimate: {rows[0]['cpu_power_w']:.1f} W; "
             f"grid intensity {rows[0]['carbon_intensity_g_per_kwh']:.0f} g CO2/kWh.", "",
             "| run | what | time, s | energy, Wh | CO2-eq, g | J per sample | mg CO2 per sample |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['description']} | {r['seconds']:.1f} | {r['energy_kwh'] * 1000:.3f} | "
                     f"{r['co2_kg'] * 1000:.3f} | {r['joules_per_sample']:.4f} | {r['mg_co2_per_sample']:.4f} |")
    (RESULTS / "energy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
