"""Task 2: profile one training epoch with torch.profiler.

Each phase of the step is wrapped in record_function, so the profiler table gives the
time spent in data loading, forward, backward and optimizer step directly.
A single trace of all ~430 steps does not fit in 7 GB of RAM, so the profiler runs with a
schedule of 50-step windows that cover the whole epoch; the per-window key averages are summed.
"""
from collections import defaultdict
import argparse
import time

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from common import RESULTS, build_model, build_optimizer, load_config, make_loaders, seed_everything

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]
WINDOW = 50


def profiled_epoch(cfg):
    seed_everything(cfg["seed"])
    train_loader, _, _, _ = make_loaders(cfg)
    model = build_model(cfg)
    optimizer = build_optimizer(cfg, model)
    criterion = nn.CrossEntropyLoss()
    model.train()
    wall = dict.fromkeys(PHASES, 0.0)
    totals = defaultdict(lambda: {"cpu_total_us": 0.0, "self_cpu_us": 0.0, "calls": 0})

    def collect(p):
        for e in p.key_averages():
            t = totals[e.key]
            t["cpu_total_us"] += e.cpu_time_total
            t["self_cpu_us"] += e.self_cpu_time_total
            t["calls"] += e.count

    with profile(activities=[ProfilerActivity.CPU], schedule=schedule(wait=0, warmup=0, active=WINDOW),
                 on_trace_ready=collect) as prof:
        t_epoch = time.perf_counter()
        it = iter(train_loader)
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                batch = next(it, None)
            if batch is None:
                break
            x, y = batch
            t1 = time.perf_counter()
            with record_function("forward"):
                loss = criterion(model(x), y)
            t2 = time.perf_counter()
            with record_function("backward"):
                optimizer.zero_grad()
                loss.backward()
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                optimizer.step()
            t4 = time.perf_counter()
            for k, a, b in zip(PHASES, (t0, t1, t2, t3), (t1, t2, t3, t4)):
                wall[k] += b - a
            prof.step()
        epoch_time = time.perf_counter() - t_epoch
    return totals, wall, epoch_time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(overrides=args.set)
    workers = cfg["data"]["num_workers"]
    totals, wall, epoch_time = profiled_epoch(cfg)

    prof_ms = {k: totals[k]["cpu_total_us"] / 1000 for k in PHASES}
    total_prof = sum(prof_ms.values())
    total_wall = sum(wall.values())

    lines = [
        f"One training epoch, CNN, batch {cfg['data']['batch_size']}, num_workers={workers}, "
        f"{torch.get_num_threads()} intra-op threads, torch {torch.__version__}.",
        f"Wall time of the profiled epoch: {epoch_time:.2f} s (profiler overhead included).",
        "",
        "| Phase | torch.profiler CPU time, s | share | perf_counter wall, s | share |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in PHASES:
        lines.append(f"| {k} | {prof_ms[k] / 1000:.2f} | {prof_ms[k] / total_prof:.1%} | "
                     f"{wall[k]:.2f} | {wall[k] / total_wall:.1%} |")
    lines.append(f"| **total** | {total_prof / 1000:.2f} | 100% | {total_wall:.2f} | 100% |")
    tag = f"workers{workers}"
    (RESULTS / f"profile_{tag}.md").write_text("\n".join(lines) + "\n")
    top = sorted(((k, v) for k, v in totals.items() if k not in PHASES and not k.startswith("ProfilerStep")),
                 key=lambda kv: -kv[1]["self_cpu_us"])[:20]
    all_self = sum(v["self_cpu_us"] for k, v in totals.items())
    table = "\n".join([f"{'op':<55}{'self CPU, s':>12}{'self %':>9}{'calls':>10}"] +
                      [f"{k[:54]:<55}{v['self_cpu_us'] / 1e6:>12.3f}{v['self_cpu_us'] / all_self:>9.1%}{v['calls']:>10}"
                       for k, v in top]) + "\n"
    (RESULTS / f"profile_{tag}_top_ops.txt").write_text(table)
    print("\n".join(lines))
    print(table)


if __name__ == "__main__":
    main()
