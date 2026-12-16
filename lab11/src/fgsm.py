"""Task 2: FGSM attack and adversarial training.

1. Attack the Lab 7 baseline and the deployed distilled student with FGSM at several epsilons.
2. Train two CNNs with the same architecture, seed, optimizer and number of epochs as the Lab 7 baseline:
   - clean:        ordinary cross-entropy training
   - adv_trained:  for every batch, generate FGSM examples with eps=0.03 against the current model,
                   train on 50% clean + 50% adversarial (half of the batch is replaced by its FGSM version)
3. Report clean vs robust accuracy, plus a transfer attack (FGSM examples crafted on the clean model)
   as a sanity check against gradient masking.

    python src/fgsm.py            # train + evaluate (~10 min on 2 CPU cores)
    python src/fgsm.py --eval     # only evaluate saved models
"""
import argparse
import time

import matplotlib
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fmnist import (MODELS_DIR, RESULTS, PixelModel, accuracy, adv_accuracy, big_cnn, fgsm,  # noqa: E402
                    load_lab07, load_lab11, load_pixel_tensors, seed_everything, write_json)

EPS = [0, 0.01, 0.02, 0.05, 0.1]
TRAIN_EPS = 0.03
EPOCHS, LR, BATCH = 8, 1e-3, 128   # same as Lab 7 baseline


def train(adversarial, log):
    seed_everything()
    d = load_pixel_tensors()
    model = PixelModel(big_cnn())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(*d["train"]), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    xv, yv = d["val"]
    history = []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = seen = 0
        for x, y in loader:
            if adversarial:
                half = len(y) // 2
                # adversarial examples for the second half of the batch, crafted against the current weights
                model.eval()
                x_adv = fgsm(model, x[half:], y[half:], TRAIN_EPS)
                model.train()
                x = torch.cat([x[:half], x_adv])
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "val_acc": accuracy(model, xv, yv),
               "val_fgsm_0.03": adv_accuracy(model, xv, yv, TRAIN_EPS), "time_s": time.perf_counter() - t0}
        history.append(row)
        log(f"{'adv' if adversarial else 'clean'} {row}")
    name = "adv_trained" if adversarial else "clean"
    torch.save({"spec": model.net.spec(), "state_dict": model.net.state_dict(), "history": history,
                "train_eps": TRAIN_EPS if adversarial else None}, MODELS_DIR / f"{name}.pt")
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    logf = open(RESULTS / "fgsm_log.txt", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    histories = {}
    if not args.eval:
        histories = {"clean": train(False, log), "adv_trained": train(True, log)}

    x, y = load_pixel_tensors()["test"]
    models = {"Lab 7 baseline": load_lab07("baseline"), "deployed student (Lab 10)": load_lab07("student_distilled"),
              "clean (this lab)": load_lab11("clean"), "adv-trained eps=0.03": load_lab11("adv_trained")}
    curves = {}
    for name, m in models.items():
        curves[name] = [adv_accuracy(m, x, y, e) for e in EPS]
        log(f"{name}: " + ", ".join(f"eps={e}: {a:.4f}" for e, a in zip(EPS, curves[name])))

    # transfer (black-box) attack: examples crafted on the clean model, evaluated on the adv-trained one.
    clean, adv = models["clean (this lab)"], models["adv-trained eps=0.03"]
    transfer = {}
    for e in EPS[1:]:
        xa = torch.cat([fgsm(clean, x[i:i + 1000], y[i:i + 1000], e) for i in range(0, len(y), 1000)])
        transfer[e] = {"on_clean_model": accuracy(clean, xa, y), "on_adv_trained": accuracy(adv, xa, y)}
        log(f"transfer eps={e}: {transfer[e]}")

    write_json(RESULTS / "fgsm.json", {"eps": EPS, "train_eps": TRAIN_EPS, "epochs": EPOCHS, "accuracy": curves,
                                        "transfer_from_clean": {str(k): v for k, v in transfer.items()},
                                        **({"history": histories} if histories else {})})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, accs in curves.items():
        ax.plot(EPS, accs, marker="o", label=name)
    ax.axvline(TRAIN_EPS, color="grey", ls=":", lw=1)
    ax.text(TRAIN_EPS + 0.002, 0.05, "training eps", color="grey", fontsize=8)
    ax.set_xlabel("FGSM epsilon (pixel scale, [0, 1])")
    ax.set_ylabel("test accuracy under attack")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("FGSM robustness, Fashion-MNIST (white-box)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fgsm_curve.png", dpi=120)

    # examples of adversarial images
    fig, axes = plt.subplots(1, len(EPS), figsize=(2 * len(EPS), 2.2))
    m = models["Lab 7 baseline"]
    for ax, e in zip(axes, EPS):
        xa = fgsm(m, x[:1], y[:1], e)
        with torch.no_grad():
            pred = m(xa).argmax(1).item()
        ax.imshow(xa[0, 0].detach(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"eps={e}\npred {pred} (true {y[0].item()})", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "fgsm_examples.png", dpi=120)

    lines = ["| model | " + " | ".join(f"eps={e}" for e in EPS) + " |", "|---|" + "---:|" * len(EPS)]
    for name, accs in curves.items():
        lines.append(f"| {name} | " + " | ".join(f"{a:.4f}" for a in accs) + " |")
    (RESULTS / "fgsm.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
