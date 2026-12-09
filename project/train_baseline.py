"""Project milestone (Lab 8): trained baseline model + metrics.json.

MLP on the processed Lab 4 features, early stopping on validation F1, decision threshold chosen
on validation (never on test). Writes artifacts/model.pt and results/metrics.json.
"""
import io
import json
import statistics
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import PROJECT, IncomeMLP, Predictor, save, write_json


def scores(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def best_threshold(y, p):
    grid = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))]), float(max(f1s))


def raw_sample_records(n=200, seed=42):
    """Raw test-like records for the end-to-end latency check (from the raw snapshot)."""
    raw = pd.read_csv(PROJECT / "data" / "raw" / "adult_raw.csv")
    cols = [c for c in raw.columns if c not in ("class", "income")]
    return raw[cols].sample(n, random_state=seed).replace({np.nan: "?"}).to_dict("records")


def main():
    proj = yaml.safe_load((PROJECT / "config.yaml").read_text())
    torch.manual_seed(proj["seed"])
    d = np.load(PROJECT / proj["paths"]["processed"])
    tr = proj["train"]
    model = IncomeMLP(d["X_train"].shape[1], proj["model"]["hidden"], proj["model"]["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(d["X_train"]), torch.from_numpy(d["y_train"]).float()),
                        batch_size=tr["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(proj["seed"]))
    best, best_state, wait, history = -1, None, 0, []
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        p_val = scores(model, d["X_val"])
        _, val_f1 = best_threshold(d["y_val"], p_val)
        history.append({"epoch": epoch, "train_loss": total / len(d["y_train"]), "val_f1": val_f1,
                        "val_auc": float(roc_auc_score(d["y_val"], p_val))})
        print(history[-1], flush=True)
        if val_f1 > best:
            best, wait = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
    model.load_state_dict(best_state)
    threshold, val_f1 = best_threshold(d["y_val"], scores(model, d["X_val"]))
    p_test = scores(model, d["X_test"])
    art = PROJECT / proj["paths"]["artifacts"]
    save(model, threshold, art / "model.pt")

    # end-to-end single-request latency: raw record -> preprocessor -> MLP
    predictor = Predictor(art)
    records = raw_sample_records()
    for r in records[:20]:
        predictor.predict([r])
    lat = []
    for r in records:
        t0 = time.perf_counter()
        predictor.predict([r])
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    size_model = (art / "model.pt").stat().st_size
    size_pre = (art / "preprocessor.joblib").stat().st_size
    lab04 = json.loads((PROJECT.parent / "lab04" / "results" / "metrics.json").read_text())["with_derived"]
    metrics = {
        "model": "IncomeMLP " + "-".join(map(str, [d["X_train"].shape[1], *proj["model"]["hidden"], 1])),
        "params": sum(p.numel() for p in model.parameters()),
        "epochs_trained": len(history), "best_epoch": int(np.argmax([h["val_f1"] for h in history]) + 1),
        "threshold_from_val": threshold, "val_f1": val_f1,
        "test": {"accuracy": float(accuracy_score(d["y_test"], p_test >= threshold)),
                 "f1": float(f1_score(d["y_test"], p_test >= threshold)),
                 "roc_auc": float(roc_auc_score(d["y_test"], p_test)),
                 "accuracy_at_0.5": float(accuracy_score(d["y_test"], p_test >= 0.5)),
                 "f1_at_0.5": float(f1_score(d["y_test"], p_test >= 0.5))},
        "lab04_logreg_test": lab04,
        "size_bytes": {"model": size_model, "preprocessor": size_pre, "total": size_model + size_pre},
        "latency_ms_single_request": {"p50": statistics.median(lat), "p95": lat[int(0.95 * len(lat)) - 1],
                                      "n": len(lat), "includes": "pandas DataFrame + sklearn preprocessor + MLP"},
        "constraints": proj["constraints"],
        "history": history,
    }
    c = proj["constraints"]
    metrics["meets_constraints"] = {
        "latency": metrics["latency_ms_single_request"]["p95"] <= c["latency_ms_p95"],
        "size": metrics["size_bytes"]["total"] / 1e6 <= c["size_mb"],
        "f1": metrics["test"]["f1"] >= c["min_test_f1"],
    }
    write_json(PROJECT / proj["paths"]["results"] / "metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
