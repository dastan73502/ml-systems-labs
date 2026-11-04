# make_moons training

2-8-8-1 tanh, BCE with logits, full-batch SGD lr 0.5 linear decay to 0.05; 140 train / 60 test points (noise 0.15, seed 42), 150 epochs.

| implementation | final train loss | test accuracy | time per epoch, ms |
|---|---:|---:|---:|
| scalar engine | 0.2453 | 0.950 | 627.3 |
| PyTorch | 0.3219 | 0.933 | 0.52 |

Engine train accuracy 0.893. One engine step builds a graph of 28668 scalar nodes for 105 parameters; PyTorch runs the same step as a few tensor kernels, so it is about 1210x faster.
