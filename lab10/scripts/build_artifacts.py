"""Task 1: select the final model artifact and freeze everything the service and the tests need.

Needs the Lab 7/8 environment (torch); run once locally, the outputs are committed so that CI and the
service only need onnxruntime + numpy:
    model/model.onnx          final model (distilled student, fp32 ONNX from Lab 8)
    model/model_card.json     where it comes from, its Lab 8 accuracy, the regression threshold
    model/reference.npz       per-image mean/std of the training images (drift reference)
    tests/data/test_1000.npz  fixed 1000 test images (uint8) + labels for the regression test
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(ROOT / "lab07" / "src"))

SOURCE_ONNX = ROOT / "lab08" / "results" / "models" / "student_distilled.onnx"
LAB8_VARIANT = "distilled student (fp32)"
N_TEST = 1000


def main():
    from torchvision import datasets
    from common import DATA_DIR, load_tensors

    (LAB / "model").mkdir(exist_ok=True)
    (LAB / "tests" / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE_ONNX, LAB / "model" / "model.onnx")

    ptq = json.loads((ROOT / "lab08" / "results" / "ptq.json").read_text())
    lab8_acc = next(r["test_acc"] for r in ptq["rows"] if r["variant"] == LAB8_VARIANT)
    card = {
        "model": "distilled student CNN (Lab 7), fp32, exported to ONNX in Lab 8",
        "source": str(SOURCE_ONNX.relative_to(ROOT)),
        "sha256": hashlib.sha256((LAB / "model" / "model.onnx").read_bytes()).hexdigest(),
        "lab8_test_accuracy_10k": lab8_acc,
        "regression_threshold": round(lab8_acc - 0.02, 4),
        "input": "float32 [1, 1, 28, 28], normalized (x/255 - 0.2860) / 0.3530",
        "output": "10 logits -> softmax probabilities",
    }
    (LAB / "model" / "model_card.json").write_text(json.dumps(card, indent=2))

    x_train, _ = load_tensors()["train"]
    flat = x_train.flatten(1).numpy()
    np.savez_compressed(LAB / "model" / "reference.npz", input_mean=flat.mean(1).astype(np.float32),
                        input_std=flat.std(1).astype(np.float32))

    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)
    np.savez_compressed(LAB / "tests" / "data" / "test_1000.npz", images=test.data[:N_TEST].numpy(),
                        labels=test.targets[:N_TEST].numpy())
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
