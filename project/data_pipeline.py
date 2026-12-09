"""Project data pipeline = the Lab 4 pipeline (ingest -> validate -> stratified split -> train-only dedup ->
preprocessor fitted on train only), plus a validation split for model selection.

    python data_pipeline.py                         # downloads with fetch_openml
    python data_pipeline.py --raw-csv adult-all.csv # offline copy (15 columns, no header)
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parent / "lab04"))

from pipeline.ingest import ingest  # noqa: E402
from pipeline.transform import build_preprocessor, drop_train_duplicates  # noqa: E402
from pipeline.validate import validate  # noqa: E402

log = logging.getLogger("lab04")


def load_config(path=PROJECT / "config.yaml"):
    proj = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((PROJECT / proj["base_config"]).read_text())
    base["seed"] = proj["seed"]
    base["split"]["test_size"] = proj["split"]["test_size"]
    base["paths"]["raw"] = str(PROJECT / proj["paths"]["raw"])
    return base, proj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-csv", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg, proj = load_config()
    seed = cfg["seed"]
    target = cfg["source"]["target"]

    raw, ingest_info = ingest(cfg, args.raw_csv)
    ingest_info["snapshot"] = Path(ingest_info["snapshot"]).relative_to(PROJECT).as_posix()
    df, val = validate(raw, cfg)
    X = df.drop(columns=[target])
    y = (df[target] == cfg["source"]["positive_label"]).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["split"]["test_size"], stratify=y,
                                              random_state=seed)
    X_tr, y_tr, n_dupes = drop_train_duplicates(X_tr, y_tr)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=proj["split"]["val_size_of_train"],
                                              stratify=y_tr, random_state=seed)

    pre = build_preprocessor(cfg, derived=True)
    pre.fit(X_tr)
    arrays = {}
    for name, Xs, ys in (("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)):
        arrays[f"X_{name}"] = pre.transform(Xs).to_numpy(np.float32)
        arrays[f"y_{name}"] = ys.to_numpy(np.int64)

    out = PROJECT / proj["paths"]["processed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    art = PROJECT / proj["paths"]["artifacts"]
    art.mkdir(exist_ok=True)
    joblib.dump(pre, art / "preprocessor.joblib")
    (art / "feature_names.json").write_text(json.dumps(list(pre.get_feature_names_out())))

    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(arrays[k].tobytes())
    manifest = {
        "raw": ingest_info, "validation_failed_checks": val["failed"],
        "train_duplicates_dropped": n_dupes,
        "rows": {k: int(len(arrays[f"y_{k}"])) for k in ("train", "val", "test")},
        "positive_rate": {k: float(arrays[f"y_{k}"].mean()) for k in ("train", "val", "test")},
        "n_features": int(arrays["X_train"].shape[1]), "processed_sha256": h.hexdigest(), "seed": seed,
    }
    res = PROJECT / proj["paths"]["results"]
    res.mkdir(exist_ok=True)
    (res / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("processed data: %s", manifest["rows"])
    log.info("features: %d, sha256 %s", manifest["n_features"], manifest["processed_sha256"])


if __name__ == "__main__":
    main()
