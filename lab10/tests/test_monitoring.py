"""Monitoring tests: drift statistics and the retraining policy."""
import numpy as np

from service.monitoring import check_drift, load_reference, psi, should_retrain


def records_from(images_norm):
    flat = images_norm.reshape(len(images_norm), -1)
    return [{"input_mean": float(m), "input_std": float(s)} for m, s in zip(flat.mean(1), flat.std(1))]


def normalized(images):
    return (images.astype(np.float32) / 255 - 0.2860) / 0.3530


def test_no_alert_on_real_test_images(test_set):
    images, _ = test_set
    report = check_drift(records_from(normalized(images[:500])), load_reference())
    assert not report["alert"], report


def test_alert_on_brightness_shift(test_set):
    images, _ = test_set
    shifted = np.clip(normalized(images[:500]) + 0.5, None, (1 - 0.2860) / 0.3530)
    report = check_drift(records_from(shifted), load_reference())
    assert report["alert"]
    assert report["features"]["input_mean"]["ks_p"] < 0.01


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6
    assert psi(x, x + 1.0) > 0.2


def test_too_few_requests_is_not_an_alert():
    assert not check_drift([{"input_mean": 0.0, "input_std": 1.0}] * 10, load_reference())["alert"]


def test_retrain_after_three_consecutive_drift_days():
    assert should_retrain([False, True, True, True], 0.88)["retrain"]
    assert not should_retrain([True, True, False], 0.88)["retrain"]
    assert not should_retrain([True, False, True, True], 0.88)["retrain"]


def test_retrain_on_accuracy_drop():
    assert should_retrain([], 0.88, 0.82)["retrain"]          # 6 points
    assert not should_retrain([], 0.88, 0.84)["retrain"]      # 4 points
