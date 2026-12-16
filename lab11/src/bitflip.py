"""Task 6 stretch: bit flips in int8-quantized weights.

Model: the distilled student CNN that is deployed in Lab 10 (106k parameters). Every weight tensor is
quantized symmetrically per output channel to int8 (two's complement, as in Lab 8). Then, for each bit
position b = 0 (LSB) ... 7 (sign bit), a random fraction of all int8 weights gets bit b flipped, the weights
are de-quantized and test accuracy is measured. 3 random seeds per setting.

    python src/bitflip.py
"""
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fmnist import RESULTS, accuracy, load_lab07, load_pixel_tensors, write_json  # noqa: E402

RATES = [1e-4, 1e-3, 1e-2]
SEEDS = [0, 1, 2]


def quantize(w):
    dims = tuple(range(1, w.dim()))
    scale = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12) / 127
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale


def flip(q, bit, rate, gen):
    u = q.view(torch.uint8).clone()   # reinterpret the int8 bits
    mask = torch.rand(u.shape, generator=gen) < rate
    u[mask] ^= (1 << bit)
    return u.view(torch.int8)


def main():
    model = load_lab07("student_distilled")
    x, y = load_pixel_tensors()["test"]
    weights = {n: p for n, p in model.named_parameters() if n.endswith("weight")}
    orig = {n: p.detach().clone() for n, p in weights.items()}
    qs = {n: quantize(w) for n, w in orig.items()}
    n_weights = sum(w.numel() for w in orig.values())

    def set_weights(qmap):
        with torch.no_grad():
            for n, (q, s) in qmap.items():
                weights[n].copy_(q.float() * s)

    set_weights(qs)
    int8_acc = accuracy(model, x, y)
    print(f"int8 weights, no flips: {int8_acc:.4f}  ({n_weights} weights)")

    res = {}
    for rate in RATES:
        res[rate] = {}
        for bit in range(8):
            accs = []
            for seed in SEEDS:
                g = torch.Generator().manual_seed(seed * 100 + bit)
                set_weights({n: (flip(q, bit, rate, g), s) for n, (q, s) in qs.items()})
                accs.append(accuracy(model, x, y))
            res[rate][bit] = {"mean": float(np.mean(accs)), "min": float(np.min(accs)), "runs": accs}
            print(f"rate {rate:g} bit {bit}: {np.mean(accs):.4f} (min {np.min(accs):.4f})", flush=True)

    # which layer is most sensitive: flip the sign bit (bit 7) at rate 1e-3 in one layer at a time
    per_layer = {}
    for name in qs:
        accs = []
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed)
            qmap = dict(qs)
            q, s = qs[name]
            qmap[name] = (flip(q, 7, 1e-3, g), s)
            set_weights(qmap)
            accs.append(accuracy(model, x, y))
        per_layer[name] = {"n_weights": qs[name][0].numel(), "acc_mean": float(np.mean(accs))}
        print(f"bit 7, rate 1e-3, only {name}: {np.mean(accs):.4f}")
    set_weights({n: (orig[n], torch.ones(1)) for n in orig})

    write_json(RESULTS / "bitflip.json", {"int8_acc": int8_acc, "n_weights": n_weights,
                                           "by_rate_and_bit": {str(r): v for r, v in res.items()},
                                           "bit7_rate1e-3_per_layer": per_layer})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for rate in RATES:
        ax.plot(range(8), [res[rate][b]["mean"] for b in range(8)], marker="o",
                label=f"{rate:g} of weights (~{int(rate * n_weights)} flips)")
    ax.axhline(int8_acc, color="grey", ls=":", label="int8, no flips")
    ax.set_xticks(range(8), ["0\nLSB", "1", "2", "3", "4", "5", "6", "7\nsign"])
    ax.set_xlabel("flipped bit")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Bit flips in int8 weights, deployed student CNN")
    fig.tight_layout()
    fig.savefig(RESULTS / "bitflip.png", dpi=120)

    lines = ["| flip rate | " + " | ".join(f"bit {b}" for b in range(8)) + " |", "|---|" + "---:|" * 8]
    for rate in RATES:
        lines.append(f"| {rate:g} | " + " | ".join(f"{res[rate][b]['mean']:.4f}" for b in range(8)) + " |")
    (RESULTS / "bitflip.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
