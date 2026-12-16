"""Shared helpers for the Adult part of Lab 11 (fairness + project hardening).

Reproduces exactly the project split (project/data_pipeline.py): the same raw snapshot, Lab 4 validation,
stratified 70/30 split, train-only de-duplication and 15% validation split, all with seed 42.
So row i of the raw test frame is row i of X_test in project/data/processed/adult.npz.

Run `cd ../project && python data_pipeline.py --raw-csv ../data/adult-all.csv` once before this.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
PROJECT = ROOT / "project"
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(exist_ok=True)

sys.path.insert(0, str(PROJECT))
from data_pipeline import load_config  # noqa: E402
from model import IncomeMLP, Predictor  # noqa: E402  (also puts lab04 on sys.path)
from pipeline.transform import drop_train_duplicates  # noqa: E402
from pipeline.validate import validate  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SENSITIVE = ["sex", "race"]


def raw_splits():
    """Raw (unprocessed) frames for train / val / test, in the same row order as the processed arrays."""
    cfg, proj = load_config()
    raw = pd.read_csv(PROJECT / proj["paths"]["raw"])
    df, _ = validate(raw, cfg)
    target, seed = cfg["source"]["target"], cfg["seed"]
    X = df.drop(columns=[target])
    y = (df[target] == cfg["source"]["positive_label"]).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["split"]["test_size"], stratify=y,
                                              random_state=seed)
    X_tr, y_tr, _ = drop_train_duplicates(X_tr, y_tr)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=proj["split"]["val_size_of_train"],
                                              stratify=y_tr, random_state=seed)
    return {"train": (X_tr.reset_index(drop=True), y_tr.to_numpy()),
            "val": (X_va.reset_index(drop=True), y_va.to_numpy()),
            "test": (X_te.reset_index(drop=True), y_te.to_numpy())}


def processed():
    _, proj = load_config()
    d = dict(np.load(PROJECT / proj["paths"]["processed"]))
    names = json.loads((PROJECT / "artifacts" / "feature_names.json").read_text())
    return d, names


def sigmoid_scores(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def best_threshold(y, p):
    grid = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def train_mlp(X_tr, y_tr, X_va, y_va, weights=None, seed=42, hidden=(128, 64), dropout=0.1,
              epochs=30, patience=5, lr=1e-3, weight_decay=1e-4, batch=256):
    """Same recipe as project/train_baseline.py (early stopping on validation F1), optional per-sample weights."""
    torch.manual_seed(seed)
    model = IncomeMLP(X_tr.shape[1], hidden, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr).float()
    wt = torch.ones(len(y_tr)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait = -1, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=gen)
        for i in range(0, len(yt), batch):
            idx = perm[i:i + batch]
            loss = (nn.functional.binary_cross_entropy_with_logits(model(Xt[idx]), yt[idx], reduction="none")
                    * wt[idx]).sum() / wt[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = sigmoid_scores(model, X_va)
        f1 = f1_score(y_va, p >= best_threshold(y_va, p))
        if f1 > best:
            best, wait, best_state = f1, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


__all__ = ["IncomeMLP", "Predictor", "SENSITIVE", "raw_splits", "processed", "sigmoid_scores",
           "best_threshold", "train_mlp", "write_json", "RESULTS", "PROJECT"]
