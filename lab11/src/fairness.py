"""Task 3: group fairness on UCI Adult.

Sex and race are used for evaluation only: the model is the project MLP recipe retrained on the project
features *without* the sex_* and race_* one-hot columns. (The deployed project model still uses them;
see report.) Then one mitigation is applied:

- reweighting (Kamiran & Calders 2012): every training row gets weight P(sex) * P(y) / P(sex, y), so that
  sex and label are independent in the weighted training set. Sex is only used at training time.

For comparison, the other option from the lab sheet is also reported: per-group decision thresholds
chosen on the validation split (needs sex at prediction time).

Metrics per group: n, base rate, accuracy, positive rate, TPR, FPR.
  demographic parity difference (DPD) = max positive rate - min positive rate
  equalized odds difference (EOD)     = max(max TPR - min TPR, max FPR - min FPR)
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from adult import RESULTS, Predictor, best_threshold, processed, raw_splits, sigmoid_scores, train_mlp, write_json

MIN_GROUP = 100   # groups smaller than this in the test split are listed but not used for DPD/EOD


def group_table(y, pred, groups):
    rows = {}
    for g in sorted(set(groups)):
        m = groups == g
        yt, yp = y[m], pred[m]
        rows[g] = {"n": int(m.sum()), "base_rate": float(yt.mean()), "accuracy": float((yt == yp).mean()),
                   "positive_rate": float(yp.mean()),
                   "TPR": float(yp[yt == 1].mean()) if (yt == 1).any() else float("nan"),
                   "FPR": float(yp[yt == 0].mean()) if (yt == 0).any() else float("nan")}
    return rows


def gaps(rows):
    big = {g: r for g, r in rows.items() if r["n"] >= MIN_GROUP}
    pr = [r["positive_rate"] for r in big.values()]
    tpr = [r["TPR"] for r in big.values()]
    fpr = [r["FPR"] for r in big.values()]
    return {"DPD": max(pr) - min(pr), "EOD": max(max(tpr) - min(tpr), max(fpr) - min(fpr)),
            "TPR_gap": max(tpr) - min(tpr), "FPR_gap": max(fpr) - min(fpr), "groups_used": sorted(big)}


def evaluate(name, y, pred, sens):
    out = {"name": name, "accuracy": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred))}
    for a, g in sens.items():
        rows = group_table(y, pred, g)
        out[a] = {"groups": rows, **gaps(rows)}
    return out


def kamiran_calders_weights(group, y):
    w = np.empty(len(y), dtype=np.float32)
    for g in np.unique(group):
        for c in (0, 1):
            m = (group == g) & (y == c)
            w[m] = (group == g).mean() * (y == c).mean() / m.mean()
    return w


def group_thresholds(p_val, y_val, g_val, target_tpr):
    """Per group: the highest threshold whose validation TPR reaches target_tpr (equal opportunity)."""
    th = {}
    for g in np.unique(g_val):
        m = g_val == g
        grid = np.linspace(0.05, 0.95, 181)
        ok = [t for t in grid if (p_val[m][y_val[m] == 1] >= t).mean() >= target_tpr]
        th[g] = float(max(ok)) if ok else 0.05
    return th


def main():
    s = raw_splits()
    d, names = processed()
    keep = [i for i, n in enumerate(names) if not n.startswith(("sex_", "race_"))]
    print(f"features: {len(names)} -> {len(keep)} (sex_*, race_* removed)")
    X = {k: d[f"X_{k}"][:, keep] for k in ("train", "val", "test")}
    y = {k: d[f"y_{k}"] for k in ("train", "val", "test")}
    sens = {k: {a: s[k][0][a].to_numpy() for a in ("sex", "race")} for k in s}

    results = []
    # reference: the deployed project model, which still has sex/race among its inputs
    dep = Predictor()
    p_dep = dep.predict_proba(s["test"][0].to_dict("records"))
    results.append(evaluate(f"deployed project model, uses sex/race (thr {dep.threshold:.2f})", y["test"],
                            (p_dep >= dep.threshold).astype(int), sens["test"]))
    # A) baseline without sensitive features
    m0 = train_mlp(X["train"], y["train"], X["val"], y["val"])
    pv0, pt0 = sigmoid_scores(m0, X["val"]), sigmoid_scores(m0, X["test"])
    t0 = best_threshold(y["val"], pv0)
    results.append(evaluate(f"no sex/race features (thr {t0:.2f})", y["test"], (pt0 >= t0).astype(int),
                            sens["test"]))

    # B) mitigation: reweighting on sex x label
    w = kamiran_calders_weights(sens["train"]["sex"], y["train"])
    m1 = train_mlp(X["train"], y["train"], X["val"], y["val"], weights=w)
    pv1, pt1 = sigmoid_scores(m1, X["val"]), sigmoid_scores(m1, X["test"])
    t1 = best_threshold(y["val"], pv1)
    results.append(evaluate(f"reweighting sex x label (thr {t1:.2f})", y["test"], (pt1 >= t1).astype(int),
                            sens["test"]))

    # C) for comparison: per-sex thresholds on model A, equal TPR on validation
    target = float((pv0[y["val"] == 1] >= t0).mean())
    th = group_thresholds(pv0, y["val"], sens["val"]["sex"], target)
    pred_c = np.array([p >= th[g] for p, g in zip(pt0, sens["test"]["sex"])]).astype(int)
    results.append(evaluate("per-sex thresholds " + ", ".join(f"{g} {t:.3f}" for g, t in th.items()),
                            y["test"], pred_c, sens["test"]))

    write_json(RESULTS / "fairness.json", {"min_group_for_gaps": MIN_GROUP, "reweighting_weights": {
        f"{g}/y={c}": float(w[(sens['train']['sex'] == g) & (y['train'] == c)][0])
        for g in ("Female", "Male") for c in (0, 1)}, "per_sex_thresholds": th, "results": results})

    # markdown tables
    lines = ["## Summary", "", "| model | accuracy | F1 | DPD sex | EOD sex | DPD race | EOD race |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['accuracy']:.4f} | {r['f1']:.4f} | {r['sex']['DPD']:.4f} | "
                     f"{r['sex']['EOD']:.4f} | {r['race']['DPD']:.4f} | {r['race']['EOD']:.4f} |")
    for r in results:
        lines += ["", f"## {r['name']}", "", "| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for a in ("sex", "race"):
            for g, row in r[a]["groups"].items():
                star = "" if row["n"] >= MIN_GROUP else " *"
                lines.append(f"| {a} | {g}{star} | {row['n']} | {row['base_rate']:.3f} | {row['accuracy']:.3f} | "
                             f"{row['positive_rate']:.3f} | {row['TPR']:.3f} | {row['FPR']:.3f} |")
    lines += ["", f"\\* fewer than {MIN_GROUP} test rows: shown, but not used for DPD/EOD."]
    (RESULTS / "fairness.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
