"""Task 5: project hardening - corruption tests and error-slice analysis for the project income model.

The model under test is the deployed project model (project/artifacts), called end to end on raw records
through project/model.py:Predictor, i.e. exactly what /predict does.

Corruptions of the raw test records (14,653 rows), each at several severities:
  numeric_noise   Gaussian noise on the 6 numeric columns, sigma = level * (train std of the column),
                  rounded and clipped to the valid range
  missing         a fraction of categorical cells replaced by "?" (field left empty in the form)
  format          a fraction of categorical cells written differently but meaning the same thing:
                  lower case, upper case, spaces instead of hyphens, extra spaces around the value
Slices: error rate and F1 on the clean test split for every value of every categorical column and for
bins of age / hours-per-week / capital gain (slices with >= 200 rows).

    python src/harden.py           # before vs after the fix (Predictor(normalize=False) vs default)
"""
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from adult import PROJECT, RESULTS, Predictor, raw_splits, write_json

NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex",
               "native-country"]
LEVELS = {"numeric_noise": [0, 0.05, 0.1, 0.2, 0.5], "missing": [0, 0.1, 0.2, 0.3, 0.5],
          "format": [0, 0.1, 0.2, 0.3, 0.5]}
MIN_SLICE = 200


def schema():
    cfg = yaml.safe_load((PROJECT.parent / "lab04" / "config.yaml").read_text())
    return cfg["schema"]["columns"]


def numeric_noise(X, level, train, rng):
    X = X.copy()
    cols = schema()
    for c in NUMERIC:
        noisy = X[c] + rng.normal(0, level * train[c].std(), len(X))
        lo, hi = cols[c].get("min", 0), cols[c].get("max", np.inf)
        X[c] = np.clip(np.round(noisy), lo, hi).astype(int)
    return X


def missing(X, level, train, rng):
    X = X.copy()
    for c in CATEGORICAL:
        X.loc[rng.random(len(X)) < level, c] = "?"
    return X


VARIANTS = [str.lower, str.upper, lambda v: v.replace("-", " "), lambda v: f"  {v} "]


def fmt(X, level, train, rng):
    X = X.copy()
    for c in CATEGORICAL:
        hit = np.where(rng.random(len(X)) < level)[0]
        kinds = rng.integers(0, len(VARIANTS), len(hit))
        col = X[c].to_numpy(dtype=object).copy()
        for i, k in zip(hit, kinds):
            col[i] = VARIANTS[k](col[i])
        X[c] = col
    return X


CORRUPTIONS = {"numeric_noise": numeric_noise, "missing": missing, "format": fmt}


def metrics(y, p, thr):
    return {"accuracy": float(accuracy_score(y, p >= thr)), "f1": float(f1_score(y, p >= thr)),
            "roc_auc": float(roc_auc_score(y, p))}


def slices(X, y, pred):
    rows = []
    frame = X.assign(age_bin=pd.cut(X["age"], [16, 25, 35, 45, 55, 65, 91], right=False).astype(str),
                     hours_bin=pd.cut(X["hours-per-week"], [0, 20, 35, 41, 50, 100], right=False).astype(str),
                     has_capital_gain=np.where(X["capital-gain"] > 0, "yes", "no"),
                     any_missing=np.where((X[CATEGORICAL] == "?").any(axis=1), "yes", "no"))
    for col in CATEGORICAL + ["age_bin", "hours_bin", "has_capital_gain", "any_missing"]:
        for v, idx in frame.groupby(col).indices.items():
            if len(idx) < MIN_SLICE:
                continue
            yt, yp = y[idx], pred[idx]
            rows.append({"feature": col, "value": str(v), "n": len(idx), "base_rate": float(yt.mean()),
                         "error_rate": float((yt != yp).mean()),
                         "f1": float(f1_score(yt, yp)) if yt.sum() >= 30 else None,
                         "fnr": float((yp[yt == 1] == 0).mean()) if yt.sum() >= 30 else None,
                         "fpr": float((yp[yt == 0] == 1).mean())})
    return rows


def run(predictor, X, y, train, seed=0):
    out = {}
    for name, fn in CORRUPTIONS.items():
        out[name] = []
        for lv in LEVELS[name]:
            Xc = fn(X, lv, train, np.random.default_rng(seed)) if lv else X
            p = predictor.predict_proba(Xc.to_dict("records"))
            out[name].append({"level": lv, **metrics(y, p, predictor.threshold)})
            print(name, lv, out[name][-1], flush=True)
    return out


def main():
    s = raw_splits()
    X, y = s["test"]
    train = s["train"][0]
    before, after = Predictor(normalize=False), Predictor()
    res = {"before": run(before, X, y, train), "after": run(after, X, y, train)}

    p = after.predict_proba(X.to_dict("records"))
    pred = (p >= after.threshold).astype(int)
    sl = slices(X, y, pred)
    res["slices"] = sl
    write_json(RESULTS / "hardening.json", res)

    lines = ["## Corruption tests (test split, 14,653 rows)", "",
             "| corruption | level | acc before | F1 before | AUC before | acc after | F1 after | AUC after |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in CORRUPTIONS:
        for b, a in zip(res["before"][name], res["after"][name]):
            lines.append(f"| {name} | {b['level']} | {b['accuracy']:.4f} | {b['f1']:.4f} | {b['roc_auc']:.4f} | "
                         f"{a['accuracy']:.4f} | {a['f1']:.4f} | {a['roc_auc']:.4f} |")
    overall_err = float((pred != y).mean())
    lines += ["", f"## Error slices (clean test split, overall error rate {overall_err:.4f}, slices with n >= {MIN_SLICE})",
              "", "Worst 12 slices by error rate:", "",
              "| feature | value | n | base rate | error rate | F1 | FNR | FPR |", "|---|---|---:|---:|---:|---:|---:|---:|"]

    def f(v):
        return "–" if v is None else f"{v:.3f}"

    for r in sorted(sl, key=lambda r: -r["error_rate"])[:12]:
        lines.append(f"| {r['feature']} | {r['value']} | {r['n']} | {r['base_rate']:.3f} | {r['error_rate']:.3f} | "
                     f"{f(r['f1'])} | {f(r['fnr'])} | {r['fpr']:.3f} |")
    lines += ["", "Worst 8 slices by F1 (slices with >= 30 positives):", "",
              "| feature | value | n | base rate | error rate | F1 | FNR | FPR |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted([r for r in sl if r["f1"] is not None], key=lambda r: r["f1"])[:8]:
        lines.append(f"| {r['feature']} | {r['value']} | {r['n']} | {r['base_rate']:.3f} | {r['error_rate']:.3f} | "
                     f"{f(r['f1'])} | {f(r['fnr'])} | {r['fpr']:.3f} |")
    (RESULTS / "hardening.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, name in zip(axes, CORRUPTIONS):
        for tag, style in (("before", "o--"), ("after", "s-")):
            pts = res[tag][name]
            ax.plot([q["level"] for q in pts], [q["f1"] for q in pts], style, label=f"F1 {tag} fix")
            ax.plot([q["level"] for q in pts], [q["roc_auc"] for q in pts], style, alpha=0.5, label=f"AUC {tag} fix")
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("severity")
        ax.set_ylim(0.3, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Project income model under input corruption (before / after hardening)")
    fig.tight_layout()
    fig.savefig(RESULTS / "hardening_curves.png", dpi=120)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
