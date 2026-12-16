"""Task 1: accuracy under test-time corruptions (Gaussian noise, blur, brightness).

Models: the Lab 7 baseline CNN, the distilled student that is deployed in Lab 10, and the
adversarially trained CNN from fgsm.py (if it exists). Every corruption is applied in pixel space
[0, 1] and the result is clipped back to [0, 1].
"""
import math

import matplotlib
import torch
import torchvision.transforms.functional as TF

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fmnist import MODELS_DIR, RESULTS, accuracy, load_lab07, load_lab11, load_pixel_tensors, write_json  # noqa: E402

NOISE = [0, 0.05, 0.1, 0.2]
BLUR = [0, 1, 2]
BRIGHT = [0.5, 0.75, 1.0, 1.25, 1.5]


def gaussian_noise(x, sigma, seed=0):
    if sigma == 0:
        return x
    g = torch.Generator().manual_seed(seed)
    return (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)


def blur(x, radius):
    """Gaussian blur with standard deviation = radius (same meaning as PIL's GaussianBlur radius)."""
    if radius == 0:
        return x
    k = 2 * math.ceil(3 * radius) + 1
    return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[float(radius)] * 2)


def brightness(x, factor):
    return (x * factor).clamp(0, 1)


CORRUPTIONS = {"gaussian_noise": (gaussian_noise, NOISE, "sigma"),
               "blur": (blur, BLUR, "radius"),
               "brightness": (brightness, BRIGHT, "factor")}


def models():
    out = {"baseline (Lab 7)": load_lab07("baseline"),
           "distilled student (deployed, Lab 10)": load_lab07("student_distilled")}
    if (MODELS_DIR / "adv_trained.pt").exists():
        out["adversarially trained (task 2)"] = load_lab11("adv_trained")
    return out


def main():
    x, y = load_pixel_tensors()["test"]
    ms = models()
    res = {}
    for cname, (fn, levels, pname) in CORRUPTIONS.items():
        res[cname] = {"param": pname, "levels": levels, "acc": {}}
        for lv in levels:
            xc = fn(x, lv)
            for mname, m in ms.items():
                res[cname]["acc"].setdefault(mname, []).append(accuracy(m, xc, y))
            print(cname, lv, {k: round(v[-1], 4) for k, v in res[cname]["acc"].items()}, flush=True)
    write_json(RESULTS / "corruption.json", res)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (cname, r) in zip(axes, res.items()):
        for mname, accs in r["acc"].items():
            ax.plot(r["levels"], accs, marker="o", label=mname)
        ax.set_title(cname.replace("_", " "))
        ax.set_xlabel(r["param"])
        ax.set_ylabel("test accuracy")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Fashion-MNIST test accuracy vs corruption severity (10k images)")
    fig.tight_layout()
    fig.savefig(RESULTS / "robustness_curves.png", dpi=120)

    # sample grid: what the corruptions look like
    img = x[:1]
    rows = [(f"noise {s}", gaussian_noise(img, s)) for s in NOISE] + [(f"blur {r}", blur(img, r)) for r in BLUR[1:]] \
        + [(f"bright {b}", brightness(img, b)) for b in (0.5, 1.5)]
    fig, axes = plt.subplots(1, len(rows), figsize=(1.6 * len(rows), 2))
    for ax, (t, im) in zip(axes, rows):
        ax.imshow(im[0, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "corruption_examples.png", dpi=120)

    lines = ["| corruption | level | " + " | ".join(ms) + " |", "|---|---:|" + "---:|" * len(ms)]
    for cname, r in res.items():
        for i, lv in enumerate(r["levels"]):
            lines.append(f"| {cname} | {r['param']}={lv} | " + " | ".join(f"{r['acc'][m][i]:.4f}" for m in ms) + " |")
    (RESULTS / "corruption.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
