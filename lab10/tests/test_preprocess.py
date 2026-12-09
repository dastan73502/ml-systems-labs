"""Unit tests for preprocessing and validation."""
import numpy as np
import pytest

from service.preprocess import InputError, input_hash, normalize, softmax, validate
from service.schema import NORM_MAX, NORM_MIN


def test_normalize_uint8_matches_training_transform():
    px = np.array([[0, 255], [128, 64]], dtype=np.uint8)
    expected = (px / 255.0 - 0.2860) / 0.3530
    assert np.allclose(normalize(px), expected, atol=1e-6)


def test_normalize_float_and_uint8_agree():
    px = np.random.default_rng(0).integers(0, 256, (28, 28), dtype=np.uint8)
    assert np.allclose(normalize(px), normalize(px / 255.0), atol=1e-6)


def test_normalize_range_endpoints():
    out = normalize(np.array([0, 255], dtype=np.uint8))
    assert out[0] == pytest.approx(NORM_MIN, abs=1e-5)
    assert out[1] == pytest.approx(NORM_MAX, abs=1e-5)


def test_normalize_rejects_out_of_range_raw_pixels():
    with pytest.raises(InputError):
        normalize(np.full((28, 28), 3.0))


def test_validate_returns_model_shape_and_dtype():
    x = validate(normalize(np.zeros((28, 28), dtype=np.uint8)).tolist())
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32


@pytest.mark.parametrize("bad, msg", [
    (np.zeros((27, 28)).tolist(), "shape"),
    (np.zeros((28, 28, 1)).tolist(), "shape"),
    ([[0.0] * 28] * 27 + [[0.0] * 27], "28 x 28"),
    (np.full((28, 28), 5.0).tolist(), "normalized"),
    (np.full((28, 28), -2.0).tolist(), "normalized"),
    ([[float("nan")] * 28] * 28, "NaN"),
])
def test_validate_rejects_bad_images(bad, msg):
    with pytest.raises(InputError, match=msg):
        validate(bad)


def test_input_hash_is_deterministic_and_sensitive():
    a = np.zeros((1, 1, 28, 28), np.float32)
    b = a.copy()
    b[0, 0, 0, 0] = 0.5
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)


def test_softmax_sums_to_one():
    p = softmax(np.array([1.0, 2.0, 3.0, 1000.0]))
    assert p.sum() == pytest.approx(1.0) and np.isfinite(p).all()
