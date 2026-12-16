"""Shared helpers for Lab 11 (Fashion-MNIST part).

All corruptions and attacks work in pixel space [0, 1]. The Lab 7 CNNs were trained on normalized
inputs, so they are wrapped in `PixelModel`, which applies the training normalization inside the
forward pass. That way FGSM gradients are taken w.r.t. the real pixels and clipping to [0, 1] is
meaningful.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
DATA_DIR = ROOT / "data"
RESULTS = LAB_DIR / "results"
MODELS_DIR = RESULTS / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "lab07" / "src"))
from common import CNN, big_cnn, load_model  # noqa: E402  (Lab 7 model definition)

SEED = 42
MEAN, STD = 0.2860, 0.3530
LAB07_MODELS = ROOT / "lab07" / "results" / "models"


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PixelModel(nn.Module):
    """Takes images in [0, 1], normalizes them like in training, runs the CNN."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net((x - MEAN) / STD)


def load_pixel_tensors():
    """Fashion-MNIST as float tensors in [0, 1]; same 55k/5k split (seed 42) as Lab 7."""
    cache = DATA_DIR / "fmnist_01.pt"
    if cache.exists():
        return torch.load(cache)
    tf = transforms.ToTensor()
    full = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=tf)
    train, val = random_split(full, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED))

    def stack(ds):
        return (torch.stack([ds[i][0] for i in range(len(ds))]), torch.tensor([ds[i][1] for i in range(len(ds))]))

    out = {"train": stack(train), "val": stack(val), "test": stack(test)}
    torch.save(out, cache)
    return out


def test_loader(batch_size=1000):
    x, y = load_pixel_tensors()["test"]
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def load_lab07(name="baseline"):
    return PixelModel(load_model(name, LAB07_MODELS)).eval()


def load_lab11(name):
    ckpt = torch.load(MODELS_DIR / f"{name}.pt", weights_only=False)
    net = CNN(**ckpt["spec"])
    net.load_state_dict(ckpt["state_dict"])
    return PixelModel(net).eval()


@torch.no_grad()
def accuracy(model, x, y, batch=1000):
    model.eval()
    correct = 0
    for i in range(0, len(y), batch):
        correct += (model(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(y)


def fgsm(model, x, y, eps):
    """x_adv = clip(x + eps * sign(dL/dx), 0, 1). Untargeted, one step."""
    if eps == 0:
        return x
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def adv_accuracy(model, x, y, eps, batch=1000):
    model.eval()
    correct = 0
    for i in range(0, len(y), batch):
        xa = fgsm(model, x[i:i + batch], y[i:i + batch], eps)
        with torch.no_grad():
            correct += (model(xa).argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(y)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
