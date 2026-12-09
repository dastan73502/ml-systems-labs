"""Preprocessing shared by the service, the tests, the load test and the drift simulation.

`normalize` turns raw pixels into the model's input space (same transform as in training);
`validate` checks a request image and raises InputError with a message the client can act on.
"""
import hashlib

import numpy as np

from .schema import HEIGHT, MEAN, NORM_MAX, NORM_MIN, RANGE_TOL, STD, WIDTH


class InputError(ValueError):
    pass


def normalize(pixels):
    """uint8 [0, 255] or float [0, 1] pixels -> normalized float32, shape preserved."""
    a = np.asarray(pixels)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    if a.size and (a.min() < 0 or a.max() > 1):
        raise InputError("raw pixels must be uint8 0..255 or float 0..1")
    return (a - MEAN) / STD


def validate(image):
    """Request payload (nested lists) -> float32 array of shape (1, 1, 28, 28)."""
    try:
        a = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28 x 28 array of numbers (rows of equal length)")
    if a.shape != (HEIGHT, WIDTH):
        raise InputError(f"image must have shape [{HEIGHT}, {WIDTH}], got {list(a.shape)}")
    if not np.isfinite(a).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(a.min()), float(a.max())
    if lo < NORM_MIN - RANGE_TOL or hi > NORM_MAX + RANGE_TOL:
        raise InputError(f"values must be normalized pixels in [{NORM_MIN:.4f}, {NORM_MAX:.4f}] "
                         f"(x/255 - {MEAN}) / {STD}; got min {lo:.4f}, max {hi:.4f}")
    return a.reshape(1, 1, HEIGHT, WIDTH)


def input_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
