"""Task 2: magnitude pruning.

Unstructured: rank weights by |w|, zero the smallest ones globally (one threshold for all layers)
or per layer (same sparsity in every layer), fine-tune 3 epochs with the mask fixed.
Structured: remove whole conv filters / fc1 neurons with the smallest L2 norm and rebuild a
physically smaller dense network, then fine-tune 3 epochs.
"""
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (CNN, RESULTS, Logger, evaluate, latency_ms, load_model, loaders, n_nonzero, n_params,
                    save_model, seed_everything, train, write_json)

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_RATIOS = [0.10, 0.25, 0.50]
FT_EPOCHS = 3
FT_LR = 5e-4
PRUNABLE = ["conv1.weight", "conv2.weight", "fc1.weight", "fc2.weight"]


def unstructured_masks(model, sparsity, scope):
    params = dict(model.named_parameters())
    masks = {}
    if sparsity == 0:
        return {n: torch.ones_like(params[n]) for n in PRUNABLE}
    if scope == "global":
        scores = torch.cat([params[n].detach().abs().flatten() for n in PRUNABLE])
        k = int(sparsity * scores.numel())
        threshold = torch.kthvalue(scores, k).values
        for n in PRUNABLE:
            masks[n] = (params[n].detach().abs() > threshold).float()
    else:
        for n in PRUNABLE:
            w = params[n].detach().abs().flatten()
            k = int(sparsity * w.numel())
            threshold = torch.kthvalue(w, k).values
            masks[n] = (params[n].detach().abs() > threshold).float()
    return masks


def apply_masks(model, masks):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, m in masks.items():
            params[n].mul_(m)


def layer_sparsity(model):
    params = dict(model.named_parameters())
    return {n: 1 - int((params[n] != 0).sum()) / params[n].numel() for n in PRUNABLE}


def keep_by_l2(weight, ratio):
    """Indices of output units to keep: drop the `ratio` fraction with the smallest L2 norm."""
    norms = weight.detach().flatten(1).norm(dim=1)
    n_keep = weight.shape[0] - int(round(ratio * weight.shape[0]))
    return norms.argsort(descending=True)[:n_keep].sort().values


def structured_prune(model, ratio):
    sd = model.state_dict()
    k1 = keep_by_l2(sd["conv1.weight"], ratio)
    w2 = sd["conv2.weight"][:, k1]
    k2 = keep_by_l2(w2, ratio)
    # fc1 input = flatten(c2, 7, 7): keep the 49 columns of every surviving conv2 channel
    cols = (k2[:, None] * 49 + torch.arange(49)[None, :]).flatten()
    w_fc1 = sd["fc1.weight"][:, cols]
    kh = keep_by_l2(w_fc1, ratio)
    small = CNN(len(k1), len(k2), len(kh))
    small.load_state_dict({
        "conv1.weight": sd["conv1.weight"][k1], "conv1.bias": sd["conv1.bias"][k1],
        "conv2.weight": w2[k2], "conv2.bias": sd["conv2.bias"][k2],
        "fc1.weight": w_fc1[kh], "fc1.bias": sd["fc1.bias"][kh],
        "fc2.weight": sd["fc2.weight"][:, kh], "fc2.bias": sd["fc2.bias"],
    })
    return small


def main():
    log = Logger("prune_log.txt")
    base = load_model("baseline")
    train_loader, val_loader, test_loader = loaders()
    base_params = n_params(base)
    base_acc = evaluate(base, test_loader)
    log(f"baseline test acc {base_acc:.4f}, {base_params:,} params")
    results = {"baseline_acc": base_acc, "unstructured": [], "structured": []}

    for scope in ("global", "layer"):
        for s in SPARSITIES:
            seed_everything()
            model = copy.deepcopy(base)
            masks = unstructured_masks(model, s, scope)
            apply_masks(model, masks)
            acc_before = evaluate(model, test_loader)
            train(model, train_loader, val_loader, FT_EPOCHS, FT_LR, masks=masks, log=log,
                  tag=f"{scope} s={s}")
            acc_after = evaluate(model, test_loader)
            row = {"scope": scope, "target_sparsity": s, "acc_before_ft": acc_before, "acc_after_ft": acc_after,
                   "nonzero_params": n_nonzero(model),
                   "param_sparsity": 1 - n_nonzero(model) / base_params,
                   "layer_sparsity": layer_sparsity(model)}
            results["unstructured"].append(row)
            log(f"{scope} s={s}: acc {acc_before:.4f} -> {acc_after:.4f}, per-layer sparsity "
                + ", ".join(f"{k.split('.')[0]} {v:.2f}" for k, v in row["layer_sparsity"].items()))
            if scope == "global" and s in (0.9, 0.95):
                save_model(model, f"pruned_global_{int(s * 100)}")
            write_json("prune.json", results)

    for r in FILTER_RATIOS:
        seed_everything()
        model = structured_prune(base, r)
        acc_before = evaluate(model, test_loader)
        train(model, train_loader, val_loader, FT_EPOCHS, FT_LR, log=log, tag=f"structured {r:.0%}")
        acc_after = evaluate(model, test_loader)
        row = {"filter_ratio": r, "spec": model.spec(), "params": n_params(model),
               "param_reduction": 1 - n_params(model) / base_params,
               "acc_before_ft": acc_before, "acc_after_ft": acc_after}
        results["structured"].append(row)
        save_model(model, f"structured_{int(r * 100)}")
        log(f"structured {r:.0%}: {model.spec()}, params {n_params(model):,} "
            f"({row['param_reduction']:.1%} removed), acc {acc_before:.4f} -> {acc_after:.4f}")
        write_json("prune.json", results)

    plot(results)


def plot(results):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for scope, color in (("global", "C0"), ("layer", "C1")):
        rows = [r for r in results["unstructured"] if r["scope"] == scope]
        xs = [r["param_sparsity"] for r in rows]
        ax.plot(xs, [r["acc_after_ft"] for r in rows], "o-", color=color, label=f"unstructured {scope}, fine-tuned")
        ax.plot(xs, [r["acc_before_ft"] for r in rows], "o:", color=color, alpha=0.5,
                label=f"unstructured {scope}, before fine-tune")
    rows = results["structured"]
    xs = [r["param_reduction"] for r in rows]
    ax.plot(xs, [r["acc_after_ft"] for r in rows], "s-", color="C2", label="structured (filters), fine-tuned")
    ax.plot(xs, [r["acc_before_ft"] for r in rows], "s:", color="C2", alpha=0.5,
            label="structured, before fine-tune")
    for r in rows:
        ax.annotate(f"{r['filter_ratio']:.0%} filters", (r["param_reduction"], r["acc_after_ft"]),
                    textcoords="offset points", xytext=(-20, 8), fontsize=8, color="C2")
    ax.axhline(results["baseline_acc"], color="grey", ls="--", lw=1, label="dense baseline")
    ax.set_xlabel("fraction of parameters removed (zeroed or deleted)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Accuracy vs sparsity (3 fine-tune epochs)")
    fig.tight_layout()
    fig.savefig(RESULTS / "sparsity_curves.png", dpi=120)

    lines = ["| method | target | params removed | acc before FT | acc after FT |", "|---|---:|---:|---:|---:|"]
    for r in results["unstructured"]:
        lines.append(f"| unstructured {r['scope']} | {r['target_sparsity']:.0%} | {r['param_sparsity']:.1%} | "
                     f"{r['acc_before_ft']:.4f} | {r['acc_after_ft']:.4f} |")
    for r in results["structured"]:
        lines.append(f"| structured L2 filters | {r['filter_ratio']:.0%} | {r['param_reduction']:.1%} | "
                     f"{r['acc_before_ft']:.4f} | {r['acc_after_ft']:.4f} |")
    (RESULTS / "prune.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
