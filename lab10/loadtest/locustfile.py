"""Task 4: Locust load test. Each simulated user posts a random image from the fixed test set as fast
as it can (no think time), so the number of users is the concurrency level.

    locust -f loadtest/locustfile.py --headless -u 10 -r 10 -t 30s --host http://127.0.0.1:8000
"""
import random
from pathlib import Path

import numpy as np
from locust import FastHttpUser, constant, task

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "test_1000.npz"
_images = np.load(DATA)["images"]
PAYLOADS = [{"image": ((img.astype(np.float32) / 255 - 0.2860) / 0.3530).tolist()} for img in _images[:200]]


class Client(FastHttpUser):
    wait_time = constant(0)    # closed loop: next request right after the previous answer

    @task
    def predict(self):
        self.client.post("/predict", json=random.choice(PAYLOADS))
