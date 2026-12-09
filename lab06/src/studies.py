"""Tasks 3-7: every run is a separate `python src/train.py --set ...` process, so each run has
its own MLflow run, its own summary JSON and its own peak-RSS measurement.

    python src/studies.py workers | batch | schedules | accum | resume | all
    python src/studies.py report      # tables and plots from results/runs/*.json
"""
import json
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import LAB_DIR, RESULTS, load_config, make_loaders

RUNS = RESULTS / "runs"
WORKERS = [0, 1, 2, 4, 8]
BATCHES = [32, 64, 128, 256, 512]


def train(*overrides, check=True):
    cmd = [sys.executable, str(LAB_DIR / "src" / "train.py"), "--set", *overrides]
    print("$", " ".join(cmd[1:]), flush=True)
    return subprocess.run(cmd, cwd=LAB_DIR, check=check).returncode


def load(name):
    return json.loads((RUNS / f"{name}.json").read_text())


# ---------- task 3: num_workers ----------

def loader_only_throughput(workers):
    cfg = load_config(overrides=[f"data.num_workers={workers}"])
    loader = make_loaders(cfg)[0]
    t0 = time.perf_counter()
    n = 0
    for x, _ in loader:
        n += x.shape[0]
    return n / (time.perf_counter() - t0)


def study_workers():
    rows = []
    for w in WORKERS:
        train(f"run_name=workers_{w}", f"data.num_workers={w}", "train.epochs=1")
        rows.append({"num_workers": w, "loader_only_samples_per_s": loader_only_throughput(w)})
    (RESULTS / "workers_loader_only.json").write_text(json.dumps(rows, indent=2))


# ---------- task 4: batch size ----------

def study_batch():
    for b in BATCHES:
        train(f"run_name=bs_{b}", f"data.batch_size={b}", "train.epochs=5")


# ---------- task 5: schedules and optimizers ----------

SCHEDULE_RUNS = {
    "sgd_step": ["optim.name=sgd", "optim.lr=0.05", "scheduler.name=step"],
    "sgd_cosine": ["optim.name=sgd", "optim.lr=0.05", "scheduler.name=cosine"],
    "sgd_plateau": ["optim.name=sgd", "optim.lr=0.05", "scheduler.name=plateau"],
    "adam_cosine": ["optim.name=adam", "optim.lr=0.001", "scheduler.name=cosine"],
}


def study_schedules():
    for name, ov in SCHEDULE_RUNS.items():
        train(f"run_name={name}", "train.epochs=10", *ov)


# ---------- task 6: gradient accumulation ----------

def study_accum():
    train("run_name=accum_direct_256", "data.batch_size=256", "train.grad_accum=1", "train.epochs=5")
    train("run_name=accum_64x4", "data.batch_size=64", "train.grad_accum=4", "train.epochs=5")


# ---------- task 7: interrupt and resume ----------

def study_resume():
    train("run_name=resume_reference", "train.epochs=6")
    code = train("run_name=resume", "train.epochs=6", "train.interrupt_after_epoch=3", check=False)
    assert code == 3, f"expected simulated crash (exit 3), got {code}"
    (RESULTS / "resume_interrupted_history.json").write_text(json.dumps(load("resume")["history"], indent=2))
    train("run_name=resume", "train.epochs=6", "checkpoint.resume=checkpoints/resume/epoch_03.pt")


# ---------- report ----------

def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def report_workers():
    loader = {r["num_workers"]: r["loader_only_samples_per_s"]
              for r in json.loads((RESULTS / "workers_loader_only.json").read_text())}
    rows, epoch_t, thr = [], [], []
    for w in WORKERS:
        s = load(f"workers_{w}")
        h = s["history"][0]
        epoch_t.append(h["epoch_time_s"])
        thr.append(h["samples_per_s"])
        rows.append([w, f"{h['epoch_time_s']:.1f}", f"{h['samples_per_s']:,.0f}", f"{loader[w]:,.0f}",
                     f"{h['val_acc']:.4f}"])
    (RESULTS / "workers.md").write_text(md_table(
        ["num_workers", "train epoch, s", "train samples/s", "loader-only samples/s", "val acc"], rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(WORKERS, thr, "o-", label="training (loader + model)")
    ax.plot(WORKERS, [loader[w] for w in WORKERS], "s--", label="data loader alone")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("samples / s")
    ax.set_xticks(WORKERS)
    ax.set_title(f"num_workers study ({torch.get_num_threads()} CPU threads)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "workers.png", dpi=120)


def report_batch():
    rows, thr, mem, acc = [], [], [], []
    for b in BATCHES:
        s = load(f"bs_{b}")
        thr.append(s["train_samples_per_s"])
        mem.append(s["peak_rss_mb"])
        acc.append(s["test_acc"])
        rows.append([b, f"{s['train_samples_per_s']:,.0f}", f"{s['peak_rss_mb']:.0f}",
                     f"{s['history'][-1]['val_acc']:.4f}", f"{s['test_acc']:.4f}",
                     s["history"][-1]["optimizer_steps"] * 5])
    (RESULTS / "batch_size.md").write_text(md_table(
        ["batch", "throughput, samples/s", "peak RSS, MB", "val acc ep 5", "test acc ep 5",
         "optimizer steps"], rows))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, ys, label in zip(axes, (thr, mem, acc),
                             ("throughput, samples/s", "peak RSS, MB", "test accuracy after 5 epochs")):
        ax.plot(BATCHES, ys, "o-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.set_xlabel("batch size")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_size.png", dpi=120)


def report_schedules():
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for name in SCHEDULE_RUNS:
        s = load(name)
        h = s["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_acc"] for r in h], "o-", ms=3, label=name)
        axes[1].plot(ep, [r["train_loss"] for r in h], "o-", ms=3, label=name)
        axes[2].plot(ep, [r["lr"] for r in h], "o-", ms=3, label=name)
        best = max(h, key=lambda r: r["val_acc"])
        rows.append([name, f"{h[-1]['val_acc']:.4f}", f"{best['val_acc']:.4f} (ep {best['epoch']})",
                     f"{s['test_acc']:.4f}", f"{h[-1]['train_loss']:.4f}", f"{h[-1]['lr']:.1e}"])
    (RESULTS / "schedules.md").write_text(md_table(
        ["run", "val acc ep 10", "best val acc", "test acc", "train loss ep 10", "lr in ep 10"], rows))
    for ax, t in zip(axes, ("validation accuracy", "training loss", "learning rate")):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "schedules.png", dpi=120)


def report_accum():
    a, b = load("accum_direct_256"), load("accum_64x4")
    rows = []
    for ra, rb in zip(a["history"], b["history"]):
        rows.append([ra["epoch"], f"{ra['train_loss']:.5f}", f"{rb['train_loss']:.5f}",
                     f"{ra['val_acc']:.4f}", f"{rb['val_acc']:.4f}",
                     ra["optimizer_steps"], rb["optimizer_steps"]])
    rows.append(["test", "", "", f"{a['test_acc']:.4f}", f"{b['test_acc']:.4f}", "", ""])
    rows.append(["samples/s", "", "", f"{a['train_samples_per_s']:,.0f}", f"{b['train_samples_per_s']:,.0f}",
                 "", ""])
    (RESULTS / "grad_accum.md").write_text(md_table(
        ["epoch", "train loss 256", "train loss 64x4", "val acc 256", "val acc 64x4", "steps 256",
         "steps 64x4"], rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, label, st in ((a, "batch 256", "o-"), (b, "batch 64 x accum 4", "x--")):
        ax.plot([r["epoch"] for r in s["history"]], [r["val_loss"] for r in s["history"]], st, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "grad_accum.png", dpi=120)


def report_resume():
    ref, res = load("resume_reference"), load("resume")
    rows = []
    for r1, r2 in zip(ref["history"], res["history"]):
        rows.append([r1["epoch"], "before crash" if r2["epoch"] <= 3 else "after resume",
                     f"{r1['val_loss']:.6f}", f"{r2['val_loss']:.6f}", f"{abs(r1['val_loss'] - r2['val_loss']):.1e}"])
    rows.append(["test acc", "", f"{ref['test_acc']:.4f}", f"{res['test_acc']:.4f}", ""])
    (RESULTS / "resume.md").write_text(md_table(
        ["epoch", "segment", "val loss uninterrupted", "val loss interrupted+resumed", "abs diff"], rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    e = [r["epoch"] for r in ref["history"]]
    ax.plot(e, [r["val_loss"] for r in ref["history"]], "o-", lw=3, alpha=0.4, label="uninterrupted")
    ax.plot([r["epoch"] for r in res["history"] if r["epoch"] <= 3],
            [r["val_loss"] for r in res["history"] if r["epoch"] <= 3], "x-", label="run 1 (killed after ep 3)")
    ax.plot([r["epoch"] for r in res["history"] if r["epoch"] >= 3],
            [r["val_loss"] for r in res["history"] if r["epoch"] >= 3], "x--", label="run 2 (resumed from ep 3)")
    ax.axvline(3, color="grey", ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "resume.png", dpi=120)


def export_mlflow():
    import mlflow
    cfg = load_config()
    mlflow.set_tracking_uri(f"sqlite:///{LAB_DIR / cfg['mlflow']['tracking_uri']}")
    df = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]])
    keep = ["run_id", "tags.mlflow.runName", "status", "start_time"] + \
        [c for c in df.columns if c.startswith("metrics.")] + \
        [f"params.{k}" for k in ("data.batch_size", "data.num_workers", "optim.name", "optim.lr",
                                 "scheduler.name", "train.epochs", "train.grad_accum")]
    df = df[[c for c in keep if c in df.columns]].sort_values("start_time")
    df.to_csv(RESULTS / "mlflow_runs.csv", index=False)
    print(f"exported {len(df)} MLflow runs")


def report():
    for fn in (report_workers, report_batch, report_schedules, report_accum, report_resume, export_mlflow):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e}")


STUDIES = {"workers": study_workers, "batch": study_batch, "schedules": study_schedules,
           "accum": study_accum, "resume": study_resume}

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "report":
        report()
    else:
        for name in (STUDIES if what == "all" else [what]):
            STUDIES[name]()
        report()
