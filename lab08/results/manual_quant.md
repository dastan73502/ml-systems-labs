Tensor: Lab 7 baseline `fc1.weight`, shape (312, 3136), max|w| = 0.5356, std = 0.0404. fp32 model test accuracy 0.9184.

| bits | scaling | levels used | MSE | SQNR, dB | max abs error | weights mapped to 0 | model test acc |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | per-tensor | 179 | 1.491e-06 | 30.4 | 0.0021 | 6.9% | 0.9185 |
| 8 | per-channel | 255 | 2.482e-07 | 38.2 | 0.0021 | 1.5% | 0.9186 |
| 4 | per-tensor | 13 | 3.545e-04 | 6.6 | 0.0383 | 76.4% | 0.9209 |
| 4 | per-channel | 15 | 8.169e-05 | 13.0 | 0.0382 | 26.3% | 0.9197 |
| 2 | per-tensor | 3 | 1.626e-03 | 0.0 | 0.2677 | 100.0% | 0.1490 |
| 2 | per-channel | 3 | 1.416e-03 | 0.6 | 0.2597 | 88.3% | 0.7987 |
