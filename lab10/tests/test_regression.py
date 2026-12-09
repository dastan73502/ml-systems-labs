"""Regression test: accuracy on the fixed 1000 test images must stay >= Lab 8 accuracy - 0.02."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from service.preprocess import normalize

LAB = Path(__file__).resolve().parents[1]


def test_accuracy_on_fixed_1000_images(test_set, model_card):
    images, labels = test_set
    sess = ort.InferenceSession(str(LAB / "model" / "model.onnx"), providers=["CPUExecutionProvider"])
    x = normalize(images).reshape(-1, 1, 28, 28).astype(np.float32)
    acc = float((sess.run(None, {"image": x})[0].argmax(1) == labels).mean())
    threshold = model_card["regression_threshold"]
    print(f"accuracy on fixed 1000 images: {acc:.4f}, threshold {threshold:.4f}")
    assert acc >= threshold, f"accuracy {acc:.4f} fell below the regression threshold {threshold:.4f}"


def test_service_and_offline_model_agree(client, test_set):
    images, _ = test_set
    sess = ort.InferenceSession(str(LAB / "model" / "model.onnx"), providers=["CPUExecutionProvider"])
    for i in range(5):
        x = normalize(images[i]).reshape(1, 1, 28, 28).astype(np.float32)
        offline = int(sess.run(None, {"image": x})[0].argmax())
        online = client.post("/predict", json={"image": normalize(images[i]).tolist()}).json()["predicted_class"]
        assert online == offline
