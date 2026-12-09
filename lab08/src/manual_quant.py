"""Task 1: quantize one weight tensor by hand (symmetric, zero-point 0) at 8, 4 and 2 bits,
per-tensor and per-channel, and measure the reconstruction error.

The tensor is fc1.weight of the Lab 7 baseline (312 x 3136, 98% of the model's parameters).
To see what the error means for the model, the dequantized tensor is also put back into the
network and test accuracy is measured with every other layer left in fp32.
"""
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from qcommon import RESULTS, evaluate, load_model, loaders, write_json

BITS = [8, 4, 2]


def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1                      # 127, 7, 1 (symmetric range, -qmax..qmax)
    if per_channel:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax   # one scale per output row
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q, scale):
    return q.float() * scale


def main():
    model = load_model("baseline")
    _, _, test_loader = loaders()
    w = model.fc1.weight.detach().clone()
    base_acc = evaluate(model, test_loader)
    signal = w.pow(2).mean()
    rows = []
    for bits in BITS:
        for per_channel in (False, True):
            q, scale = quantize(w, bits, per_channel)
            w_hat = dequantize(q, scale)
            mse = (w - w_hat).pow(2).mean().item()
            m = copy.deepcopy(model)
            with torch.no_grad():
                m.fc1.weight.copy_(w_hat)
            row = {"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                   "levels_used": int(q.unique().numel()), "mse": mse,
                   "sqnr_db": 10 * torch.log10(signal / mse).item(),
                   "max_abs_err": (w - w_hat).abs().max().item(),
                   "zeroed_fraction": (q == 0).float().mean().item(),
                   "test_acc": evaluate(m, test_loader)}
            rows.append(row)
            print(row, flush=True)
    write_json("manual_quant.json", {"tensor": "baseline fc1.weight", "shape": list(w.shape),
                                     "w_absmax": w.abs().max().item(), "w_std": w.std().item(),
                                     "fp32_test_acc": base_acc, "rows": rows})

    lines = [f"Tensor: Lab 7 baseline `fc1.weight`, shape {tuple(w.shape)}, max|w| = {w.abs().max():.4f}, "
             f"std = {w.std():.4f}. fp32 model test accuracy {base_acc:.4f}.", "",
             "| bits | scaling | levels used | MSE | SQNR, dB | max abs error | weights mapped to 0 | "
             "model test acc |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['bits']} | {r['scaling']} | {r['levels_used']} | {r['mse']:.3e} | {r['sqnr_db']:.1f} | "
                     f"{r['max_abs_err']:.4f} | {r['zeroed_fraction']:.1%} | {r['test_acc']:.4f} |")
    (RESULTS / "manual_quant.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # weight histogram with the per-tensor 4-bit grid
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(w.flatten().numpy(), bins=300, color="C0")
    _, s4 = quantize(w, 4, False)
    for k in range(-7, 8):
        axes[0].axvline(k * s4.item(), color="C3", lw=0.6, alpha=0.7)
    axes[0].set_yscale("log")
    axes[0].set_title("fc1.weight histogram, red = per-tensor 4-bit levels")
    for scaling, mk in (("per-tensor", "o-"), ("per-channel", "s--")):
        r = [x for x in rows if x["scaling"] == scaling]
        axes[1].plot([x["bits"] for x in r], [x["mse"] for x in r], mk, label=scaling)
    axes[1].set_yscale("log")
    axes[1].set_xticks(BITS)
    axes[1].set_xlabel("bits")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Reconstruction MSE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=120)


if __name__ == "__main__":
    main()
