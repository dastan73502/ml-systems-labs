import copy
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(exist_ok=True)

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


# ---------- config ----------

def _parse_value(text):
    return yaml.safe_load(text)


def set_key(cfg, dotted, value):
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key: {dotted}")
    node[keys[-1]] = value


def load_config(path=LAB_DIR / "config.yaml", overrides=None):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_key(cfg, key, _parse_value(value))
    return cfg


def with_overrides(cfg, **dotted):
    cfg = copy.deepcopy(cfg)
    for k, v in dotted.items():
        set_key(cfg, k.replace("__", "."), v)
    return cfg


def flatten(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def lab_path(p):
    p = Path(p)
    return p if p.is_absolute() else LAB_DIR / p


# ---------- reproducibility ----------

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------- data ----------

def load_datasets(cfg):
    root = lab_path(cfg["data"]["root"])
    full_train = datasets.FashionMNIST(root, train=True, download=True, transform=TRANSFORM)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=TRANSFORM)
    n_val = cfg["data"]["val_size"]
    train, val = random_split(full_train, [len(full_train) - n_val, n_val],
                              generator=torch.Generator().manual_seed(cfg["seed"]))
    return train, val, test


def make_loaders(cfg, datasets_=None):
    train, val, test = datasets_ or load_datasets(cfg)
    d = cfg["data"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    workers = d["num_workers"]
    train_loader = DataLoader(train, batch_size=d["batch_size"], shuffle=True, generator=gen,
                              num_workers=workers, persistent_workers=workers > 0)
    val_loader = DataLoader(val, batch_size=d["eval_batch_size"], num_workers=workers)
    test_loader = DataLoader(test, batch_size=d["eval_batch_size"], num_workers=workers)
    return train_loader, val_loader, test_loader, gen


# ---------- model (CNN from Lab 3) ----------

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


MODELS = {"CNN": CNN}


def build_model(cfg):
    return MODELS[cfg["model"]["name"]]()


def build_optimizer(cfg, model):
    o = cfg["optim"]
    if o["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    raise ValueError(o["name"])


def build_scheduler(cfg, optimizer):
    s = cfg["scheduler"]
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    raise ValueError(s["name"])


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        loss_sum += criterion(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, correct / total
