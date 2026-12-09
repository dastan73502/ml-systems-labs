import io
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

SEED = 42
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR.parent / "data"
RESULTS = LAB_DIR / "results"
MODELS_DIR = RESULTS / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------- data: decoded once into tensors, so every experiment pays the same (small) loading cost ----------

def _to_tensors(ds):
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.tensor([ds[i][1] for i in range(len(ds))])
    return x, y


def load_tensors():
    cache = DATA_DIR / "fmnist_normalized.pt"
    if cache.exists():
        return torch.load(cache)
    full = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=TRANSFORM)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=TRANSFORM)
    train, val = random_split(full, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED))
    out = {"train": _to_tensors(train), "val": _to_tensors(val), "test": _to_tensors(test)}
    torch.save(out, cache)
    return out


def loaders(batch_size=128, extra_train=None):
    t = load_tensors()
    train_parts = list(t["train"]) + ([extra_train] if extra_train is not None else [])
    gen = torch.Generator().manual_seed(SEED)
    return (DataLoader(TensorDataset(*train_parts), batch_size=batch_size, shuffle=True, generator=gen),
            DataLoader(TensorDataset(*t["val"]), batch_size=1000),
            DataLoader(TensorDataset(*t["test"]), batch_size=1000))


# ---------- models ----------

class CNN(nn.Module):
    """conv(1->c1) - pool - conv(c1->c2) - pool - fc(c2*7*7 -> h) - fc(h -> 10)."""

    def __init__(self, c1, c2, hidden):
        super().__init__()
        self.c1, self.c2, self.hidden = c1, c2, hidden
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)

    def spec(self):
        return {"c1": self.c1, "c2": self.c2, "hidden": self.hidden}


def big_cnn():          # ~1.0M parameters, 98% of them in fc1
    return CNN(32, 64, 312)


def small_cnn():        # ~106k parameters
    return CNN(16, 32, 64)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


def save_model(model, name, extra=None):
    torch.save({"spec": model.spec(), "state_dict": model.state_dict(), **(extra or {})}, MODELS_DIR / f"{name}.pt")


def load_model(name, models_dir=MODELS_DIR):
    ckpt = torch.load(Path(models_dir) / f"{name}.pt", weights_only=False)
    m = CNN(**ckpt["spec"])
    m.load_state_dict(ckpt["state_dict"])
    return m.eval()


# ---------- training ----------

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    """alpha * CE(student, y) + (1 - alpha) * T^2 * KL(p_teacher^T || p_student^T).

    F.kl_div(log q, p) computes KL(p || q): the teacher distribution is the target, the usual
    Hinton et al. formulation. The T^2 factor keeps the soft-target gradients on the same scale as CE.
    """
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean")
    return alpha * ce + (1 - alpha) * T * T * kl


def train(model, train_loader, val_loader, epochs, lr, masks=None, kd=None, log=print, tag=""):
    """masks: {param_name: 0/1 tensor} re-applied after every step (fixed sparsity pattern).
    kd: {"T": .., "alpha": ..} -> train_loader yields (x, y, teacher_logits)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    params = dict(model.named_parameters())
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum = seen = 0
        for batch in train_loader:
            x, y = batch[0], batch[1]
            logits = model(x)
            loss = kd_loss(logits, batch[2], y, kd["T"], kd["alpha"]) if kd else F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if masks:
                with torch.no_grad():
                    for name, m in masks.items():
                        params[name].mul_(m)
            loss_sum += loss.item() * y.numel()
            seen += y.numel()
        val_acc = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "val_acc": val_acc,
                        "time_s": time.perf_counter() - t0})
        log(f"{tag} epoch {epoch}/{epochs} loss {loss_sum / seen:.4f} val acc {val_acc:.4f} "
            f"({time.perf_counter() - t0:.1f} s)")
    return history


# ---------- cost measurements ----------

@torch.no_grad()
def latency_ms(model, batch=1, warmup=20, reps=200):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def state_dict_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def macs(model):
    """Dense MACs per sample and MACs that touch a non-zero weight (what a perfect sparse kernel would do)."""
    out = {"dense": 0, "nonzero": 0}

    def hook(mod, inp, outp):
        w = mod.weight
        if isinstance(mod, nn.Conv2d):
            per_out = w[0].numel()
            spatial = outp.shape[2] * outp.shape[3]
            dense = outp.shape[1] * spatial * per_out
            nz = int((w != 0).sum()) * spatial
        else:
            dense = w.numel()
            nz = int((w != 0).sum())
        out["dense"] += dense
        out["nonzero"] += nz

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for h in hs:
        h.remove()
    return out


def write_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2))


def read_json(name):
    return json.loads((RESULTS / name).read_text())


class Logger:
    def __init__(self, filename):
        self.path = RESULTS / filename
        self.lines = []

    def __call__(self, line):
        print(line, flush=True)
        self.lines.append(line)
        self.path.write_text("\n".join(self.lines) + "\n")
