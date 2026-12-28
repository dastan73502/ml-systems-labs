"""YAML-driven training script.

    python src/train.py                                  # config.yaml as is
    python src/train.py --set run_name=sgd optim.name=sgd optim.lr=0.05
    python src/train.py --set checkpoint.resume=checkpoints/resume/last.pt run_name=resume
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from common import (LAB_DIR, build_model, build_optimizer, build_scheduler, evaluate, flatten,
                    lab_path, load_config, make_loaders, seed_everything)


def peak_rss_mb():
    """Peak resident memory of this process. `resource` exists only on Unix, so Windows uses psutil."""
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux reports KB


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class Tracker:
    """Thin wrapper so the script also runs with mlflow.enabled: false."""

    def __init__(self, cfg, run_id=None):
        self.enabled = cfg["mlflow"]["enabled"]
        self.run_id = run_id
        if not self.enabled:
            return
        import mlflow
        self.mlflow = mlflow
        mlflow.set_tracking_uri(f"sqlite:///{lab_path(cfg['mlflow']['tracking_uri'])}")
        name = cfg["mlflow"]["experiment"]
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=lab_path(cfg["mlflow"]["artifact_dir"]).as_uri())
        mlflow.set_experiment(name)
        run = mlflow.start_run(run_id=run_id, run_name=None if run_id else cfg["run_name"])
        self.run_id = run.info.run_id
        if run_id is None:
            mlflow.log_params(flatten(cfg))

    def metrics(self, values, step):
        if self.enabled:
            self.mlflow.log_metrics(values, step=step)

    def artifact(self, path):
        if self.enabled:
            self.mlflow.log_artifact(str(path))

    def end(self, status="FINISHED"):
        if self.enabled:
            self.mlflow.end_run(status=status)


def train_one_epoch(model, loader, optimizer, criterion, accum, max_batches=None):
    model.train()
    loss_sum, correct, seen, steps = 0.0, 0, 0, 0
    n_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    optimizer.zero_grad()
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        logits = model(x)
        loss = criterion(logits, y)
        (loss / accum).backward()
        if (i + 1) % accum == 0 or i + 1 == n_batches:
            optimizer.step()
            optimizer.zero_grad()
            steps += 1
        loss_sum += loss.item() * y.numel()
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.numel()
    return loss_sum / seen, correct / seen, seen, steps


def run(cfg):
    seed_everything(cfg["seed"])
    train_loader, val_loader, test_loader, loader_gen = make_loaders(cfg)
    model = build_model(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    criterion = nn.CrossEntropyLoss()

    ckpt_dir = lab_path(cfg["checkpoint"]["dir"]) / cfg["run_name"]
    start_epoch, history, run_id = 1, [], None
    if cfg["checkpoint"]["resume"]:
        state = torch.load(lab_path(cfg["checkpoint"]["resume"]), weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        loader_gen.set_state(state["loader_rng"])
        start_epoch = state["epoch"] + 1
        history = state["history"]
        run_id = state["mlflow_run_id"]
        print(f"resumed from {cfg['checkpoint']['resume']} at epoch {state['epoch']}")

    tracker = Tracker(cfg, run_id)
    t = cfg["train"]
    train_time = 0.0
    train_samples = 0
    for epoch in range(start_epoch, t["epochs"] + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc, seen, steps = train_one_epoch(model, train_loader, optimizer, criterion,
                                                       t["grad_accum"], t["max_batches"])
        dt = time.perf_counter() - t0
        train_time += dt
        train_samples += seen
        val_loss, val_acc = evaluate(model, val_loader)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss) if cfg["scheduler"]["name"] == "plateau" else scheduler.step()
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss,
               "val_acc": val_acc, "lr": lr, "epoch_time_s": dt, "samples_per_s": seen / dt,
               "optimizer_steps": steps}
        history.append(row)
        tracker.metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(f"[{cfg['run_name']}] epoch {epoch}/{t['epochs']}  train {tr_loss:.4f}/{tr_acc:.4f}  "
              f"val {val_loss:.4f}/{val_acc:.4f}  lr {lr:.2e}  {seen / dt:,.0f} samples/s", flush=True)

        state = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "torch_rng": torch.get_rng_state(), "loader_rng": loader_gen.get_state(),
            "history": history, "config": cfg, "mlflow_run_id": tracker.run_id,
        }
        save_checkpoint(ckpt_dir / f"epoch_{epoch:02d}.pt", state)
        save_checkpoint(ckpt_dir / "last.pt", state)

        if t["interrupt_after_epoch"] is not None and epoch == t["interrupt_after_epoch"]:
            print(f"[{cfg['run_name']}] simulated interruption after epoch {epoch}", flush=True)
            tracker.end(status="KILLED")
            write_summary(cfg, history, None, train_time, train_samples, "interrupted", tracker.run_id)
            sys.exit(3)

    test_loss, test_acc = evaluate(model, test_loader)
    tracker.metrics({"test_loss": test_loss, "test_acc": test_acc, "peak_rss_mb": peak_rss_mb()},
                    step=t["epochs"])
    model_path = ckpt_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    cfg_path = ckpt_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    summary_path = write_summary(cfg, history, test_acc, train_time, train_samples, "finished", tracker.run_id)
    for p in (cfg_path, model_path, summary_path):
        tracker.artifact(p)
    tracker.end()
    print(f"[{cfg['run_name']}] test acc {test_acc:.4f}  peak RSS {peak_rss_mb():.0f} MB", flush=True)
    return test_acc


def write_summary(cfg, history, test_acc, train_time, train_samples, status, run_id):
    out = lab_path(cfg["output"]["summary_dir"])
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": cfg["run_name"], "status": status, "mlflow_run_id": run_id,
        "test_acc": test_acc,
        "train_samples_per_s": train_samples / train_time if train_time else None,
        "peak_rss_mb": peak_rss_mb(), "threads": torch.get_num_threads(),
        "history": history, "config": cfg,
    }
    path = out / f"{cfg['run_name']}.json"
    path.write_text(json.dumps(summary, indent=2))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(LAB_DIR / "config.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="dotted.key=value overrides")
    args = ap.parse_args()
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
