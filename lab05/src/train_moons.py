import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from engine import Value
from nn import MLP, bce_with_logits

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 42
HIDDEN = [8, 8]
EPOCHS = 150
LR = 0.5


def data():
    X, y = make_moons(n_samples=200, noise=0.15, random_state=SEED)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)


def accuracy_engine(model, X, y):
    pred = [1 if model([Value(v) for v in x]).data > 0 else 0 for x in X]
    return float(np.mean(np.array(pred) == y))


def train_engine(Xtr, ytr, Xte, yte):
    random.seed(SEED)
    model = MLP(2, HIDDEN + [1])
    hist = []
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        loss = sum(bce_with_logits(model([Value(v) for v in x]), float(t)) for x, t in zip(Xtr, ytr)) / len(Xtr)
        model.zero_grad()
        loss.backward()
        lr = LR * (1 - 0.9 * epoch / EPOCHS)
        for p in model.parameters():
            p.data -= lr * p.grad
        hist.append(loss.data)
    secs = time.perf_counter() - start
    return model, hist, secs, len(loss.topo())


def train_torch(Xtr, ytr, Xte, yte):
    torch.manual_seed(SEED)
    sizes = [2] + HIDDEN + [1]
    mods = []
    for i in range(len(sizes) - 1):
        mods.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            mods.append(torch.nn.Tanh())
    net = torch.nn.Sequential(*mods)
    opt = torch.optim.SGD(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1 - 0.9 * e / EPOCHS)
    X = torch.tensor(Xtr, dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32)
    hist = []
    start = time.perf_counter()
    for _ in range(EPOCHS):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append(loss.item())
    secs = time.perf_counter() - start
    with torch.no_grad():
        acc = float((net(torch.tensor(Xte, dtype=torch.float32)).squeeze(-1) > 0).float().eq(torch.tensor(yte)).float().mean())
    return net, hist, secs, acc


def plot(model, Xtr, ytr, hist_e, hist_t):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(hist_e, label="engine")
    ax[0].plot(hist_t, label="PyTorch", linestyle="--")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("train BCE loss")
    ax[0].set_title("Training loss")
    ax[0].legend()
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 60), np.linspace(-1.1, 1.6, 45))
    zz = np.array([model([Value(a), Value(b)]).data for a, b in zip(xx.ravel(), yy.ravel())]).reshape(xx.shape)
    ax[1].contourf(xx, yy, zz > 0, alpha=0.3, cmap="coolwarm")
    ax[1].scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, cmap="coolwarm", s=12, edgecolors="k", linewidths=0.3)
    ax[1].set_title("Engine decision boundary (train)")
    fig.tight_layout()
    fig.savefig(RESULTS / "moons.png", dpi=120)


def main():
    RESULTS.mkdir(exist_ok=True)
    Xtr, Xte, ytr, yte = data()
    model, hist_e, secs_e, nodes = train_engine(Xtr, ytr, Xte, yte)
    acc_tr = accuracy_engine(model, Xtr, ytr)
    acc_te = accuracy_engine(model, Xte, yte)
    _, hist_t, secs_t, acc_t = train_torch(Xtr, ytr, Xte, yte)
    plot(model, Xtr, ytr, hist_e, hist_t)
    res = {
        "model": f"2-{'-'.join(map(str, HIDDEN))}-1 tanh, BCE with logits, full-batch SGD lr {LR} linear decay to {LR * 0.1}",
        "train": len(Xtr), "test": len(Xte), "epochs": EPOCHS,
        "params": len(model.parameters()), "graph_nodes_per_step": nodes,
        "engine": {"final_loss": hist_e[-1], "train_acc": acc_tr, "test_acc": acc_te, "seconds": secs_e, "ms_per_epoch": 1000 * secs_e / EPOCHS},
        "torch": {"final_loss": hist_t[-1], "test_acc": acc_t, "seconds": secs_t, "ms_per_epoch": 1000 * secs_t / EPOCHS},
    }
    (RESULTS / "moons.json").write_text(json.dumps(res, indent=2))
    e, t = res["engine"], res["torch"]
    lines = [
        "# make_moons training",
        "",
        f"{res['model']}; {res['train']} train / {res['test']} test points (noise 0.15, seed {SEED}), {EPOCHS} epochs.",
        "",
        "| implementation | final train loss | test accuracy | time per epoch, ms |",
        "|---|---:|---:|---:|",
        f"| scalar engine | {e['final_loss']:.4f} | {e['test_acc']:.3f} | {e['ms_per_epoch']:.1f} |",
        f"| PyTorch | {t['final_loss']:.4f} | {t['test_acc']:.3f} | {t['ms_per_epoch']:.2f} |",
        "",
        f"Engine train accuracy {e['train_acc']:.3f}. One engine step builds a graph of {nodes} scalar nodes for {res['params']} parameters; PyTorch runs the same step as a few tensor kernels, so it is about {e['ms_per_epoch'] / t['ms_per_epoch']:.0f}x faster.",
    ]
    (RESULTS / "moons.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
