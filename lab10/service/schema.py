"""Task 1: input and output schema of the inference service.

Input:  one Fashion-MNIST image, 28 x 28 grayscale, float32, already normalized with the training
        transform  x_norm = (pixel / 255 - 0.2860) / 0.3530,  so every value lies in [NORM_MIN, NORM_MAX].
Output: probabilities for the 10 classes (softmax of the logits), summing to 1.
"""
from typing import List

from pydantic import BaseModel, Field

HEIGHT = WIDTH = 28
MEAN, STD = 0.2860, 0.3530
NORM_MIN = (0.0 - MEAN) / STD        # -0.8102
NORM_MAX = (1.0 - MEAN) / STD        #  2.0227
RANGE_TOL = 1e-3
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
           "Ankle boot"]


class PredictRequest(BaseModel):
    image: List[List[float]] = Field(..., description="28 x 28 normalized float32 grayscale image")


class PredictResponse(BaseModel):
    probabilities: List[float] = Field(..., description="10 class probabilities, sum to 1")
    predicted_class: int
    label: str
    confidence: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    model_sha256: str
    uptime_s: float
