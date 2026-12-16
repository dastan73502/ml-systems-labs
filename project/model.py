import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import torch
import yaml
from torch import nn

PROJECT = Path(__file__).resolve().parent
# the pickled preprocessor uses the custom transformers from the Lab 4 pipeline package
sys.path.insert(0, str(PROJECT.parent / "lab04"))


class IncomeMLP(nn.Module):
    def __init__(self, n_in, hidden=(128, 64), dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.spec = {"n_in": n_in, "hidden": list(hidden), "dropout": dropout}

    def forward(self, x):
        return self.net(x).squeeze(-1)


def save(model, threshold, path):
    torch.save({"spec": model.spec, "state_dict": model.state_dict(), "threshold": threshold}, path)


def load(path=PROJECT / "artifacts" / "model.pt"):
    ckpt = torch.load(path, weights_only=False)
    m = IncomeMLP(**ckpt["spec"])
    m.load_state_dict(ckpt["state_dict"])
    return m.eval(), ckpt["threshold"]


def _key(value):
    """Spelling-insensitive key: 'Self-emp-inc', ' self emp inc ', 'SELF_EMP_INC' -> 'self emp inc'."""
    return " ".join(str(value).strip().lower().replace("-", " ").replace("_", " ").split())


class InputNormalizer:
    """Maps categorical values to the exact training vocabulary (Lab 4 schema).

    Added in Lab 11 (project hardening): the one-hot encoder uses handle_unknown="ignore", so a value written
    differently from the training data ("private", "Married civ spouse", " Male ") silently became an
    all-zero one-hot vector and the model still answered. Now every value is matched case-, space- and
    hyphen-insensitively; values that still do not match are reported as unknown.
    """

    def __init__(self, schema_path=PROJECT.parent / "lab04" / "config.yaml"):
        cols = yaml.safe_load(Path(schema_path).read_text())["schema"]["columns"]
        self.vocab = {c: {_key(a): a for a in spec["allowed"]}
                      for c, spec in cols.items() if spec["type"] == "category" and c != "income"}

    def allowed(self, column):
        return sorted(v for v in self.vocab[column].values() if v != "?")

    def normalize(self, records):
        """-> (records with canonical values, [(row, column, value) that are not in the vocabulary])."""
        out, unknown = [], []
        for i, rec in enumerate(records):
            rec = dict(rec)
            for col, vocab in self.vocab.items():
                if col in rec:
                    canon = vocab.get(_key(rec[col]))
                    if canon is None:
                        unknown.append((i, col, rec[col]))
                        canon = "?"          # offline/batch use: treat as missing -> imputed like in training
                    rec[col] = canon
            out.append(rec)
        return out, unknown


class Predictor:
    """Raw census record(s) -> P(income > 50K). Preprocessor fitted in data_pipeline.py on train only."""

    def __init__(self, artifacts=PROJECT / "artifacts", normalize=True):
        self.pre = joblib.load(Path(artifacts) / "preprocessor.joblib")
        self.model, self.threshold = load(Path(artifacts) / "model.pt")
        self.columns = list(self.pre.feature_names_in_)
        self.normalizer = InputNormalizer() if normalize else None

    @torch.no_grad()
    def predict_proba(self, records):
        if self.normalizer is not None:
            records, _ = self.normalizer.normalize(records)
        df = pd.DataFrame(records, columns=self.columns)
        x = torch.from_numpy(self.pre.transform(df).to_numpy("float32"))
        return torch.sigmoid(self.model(x)).numpy()

    def predict(self, records):
        p = self.predict_proba(records)
        return [{"p_over_50k": float(v), "label": ">50K" if v >= self.threshold else "<=50K"} for v in p]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
