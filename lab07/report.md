# Lab 07: Compression: pruning and distillation

An oversized CNN (1.0M parameters) is trained on Fashion-MNIST and then compressed three ways: unstructured magnitude pruning (global and per layer), structured filter pruning, and knowledge distillation into a 106k-parameter student. Each variant is measured on accuracy, size, MACs, latency and estimated energy.

## How to run

```
cd lab07
pip install -r requirements.txt   # separate environment, not the root one
python src/baseline.py       # 1. oversized baseline
python src/prune.py          # 2. unstructured + structured pruning, 3 fine-tune epochs each
python src/latency_size.py   # 3. latency, dense vs CSR size
python src/distill.py        # 4. student with and without teacher
python src/summary.py        # 5. efficiency-pillar table (CodeCarbon)
```

| File | Content |
|---|---|
| `src/common.py` | data (decoded once into tensors), `CNN(c1, c2, hidden)`, training loop with fixed masks / KD loss, MACs, latency, size |
| `src/baseline.py` | task 1 |
| `src/prune.py` | task 2: global and layer-wise masks, L2 filter pruning that rebuilds a smaller network |
| `src/latency_size.py` | task 3: dense vs CSR execution and storage |
| `src/distill.py` | task 4 |
| `src/summary.py` | task 5 |

Models are saved in `results/models/` (they are reused by Lab 8). Three of them (`pruned_global_95.pt`, `structured_10.pt`, `structured_25.pt`) are not in git, so on a fresh clone run `prune.py` before `latency_size.py`; it repeats all fine-tuning runs and overwrites the pruning results. Hardware: 2-vCPU Linux VM, PyTorch 2.15 (see `requirements.txt`), 2 threads. Latency is the median of 200 calls after 20 warm-up calls.

## 1. Oversized baseline

```
(B,1,28,28) → Conv 1→32 3×3 → ReLU → MaxPool → Conv 32→64 3×3 → ReLU → MaxPool → Flatten 3136
            → Linear 3136→312 → ReLU → Linear 312→10
```

| params | of which fc1 | size (state_dict) | MACs / image | test acc (8 epochs, Adam 1e-3) | latency b1 / b64 |
|---:|---:|---:|---:|---:|---:|
| **1,000,690** | 978,432 (97.8%) | 4.01 MB | 4.82M | **0.9184** | 0.41-0.83 ms / 9.2-12.1 ms |

Parameters and compute are in different places. 98% of the **parameters** are in `fc1`, but 75% of the **MACs** are in `conv2` (64 filters × 32×9 weights × 14×14 positions = 3.6M MACs). This decides which pruning method helps what. (Latency is given as a range over three measurements of the same dense model: 0.41 / 9.24 ms in `baseline.py`, 0.59 / 10.95 ms in `latency_size.py` and 0.83 / 12.11 ms in `distill.py`. This spread, up to a factor of 2 at batch 1, is the noise level on this VM.)

## 2. Magnitude pruning

- **Global:** one threshold on |w| over all four weight tensors (biases are not pruned).
- **Per layer:** every weight tensor gets the same sparsity.
- The mask is fixed. It is re-applied after every optimizer step during the 3 fine-tune epochs (Adam, lr 5e-4), so pruned weights stay exactly zero.
- **Structured:** remove the 10/25/50% conv1 filters, conv2 filters and fc1 neurons with the smallest L2 norm, slice the matching input channels of the next layer, and build a physically smaller `CNN(c1, c2, hidden)`. Then fine-tune 3 epochs.

![sparsity](results/sparsity_curves.png)

| method | target | params removed | acc right after pruning | acc after 3 fine-tune epochs |
|---|---:|---:|---:|---:|
| unstructured global | 0% | 0% | 0.9184 | 0.9258 |
| | 25% | 25% | 0.9189 | 0.9168 |
| | 50% | 50% | 0.9190 | 0.9259 |
| | 75% | 75% | 0.9135 | 0.9274 |
| | 90% | 90% | 0.8818 | **0.9267** |
| | 95% | 95% | 0.7602 | 0.9206 |
| unstructured per layer | 0% | 0% | 0.9184 | 0.9280 |
| | 25% | 25% | 0.9142 | 0.9262 |
| | 50% | 50% | 0.8000 | 0.9214 |
| | 75% | 75% | 0.4162 | 0.9159 |
| | 90% | 90% | 0.1579 | 0.8801 |
| | 95% | 95% | 0.1068 | 0.8513 |
| structured (L2 filters) | 10% | 18.3% | 0.9146 | 0.9251 |
| | 25% | 43.7% | 0.8842 | 0.9236 |
| | 50% | 74.9% | 0.8390 | 0.9226 |

Table as generated: `results/prune.md`, log: `results/prune_log.txt`.

- **Noise level.** The variants did not see the data in the same order: `prune.py` creates the shuffled DataLoader once and does not reset its generator between variants, so each one continues from where the previous one stopped. The two 0% rows are the same experiment except for this order, and they give 0.9258 and 0.9280. Every variant was also run only once. Differences of 0.2-0.3 points may therefore be noise.
- The fair reference is the **0% rows after fine-tuning (0.9258 and 0.9280)**: 3 more epochs help even without pruning, because the baseline was not fully converged.
- **Global pruning holds accuracy up to 90%** (0.9267, between the two references) and loses 0.5-0.7 points at 95%. Without fine-tuning it already keeps 0.88 at 90%: most of fc1's weights barely matter.
- **Global beats per-layer from 50% sparsity on**, and the gap grows with sparsity: 0.5 points at 50%, 1.2 at 75%, 4.7 at 90% and 6.9 at 95%. Only the gaps at 90% and 95% are far above the noise. At 25% the order is reversed (0.9168 global vs 0.9262 per layer): the global run dropped in its last epoch (validation 0.9312 → 0.9214, `results/prune_log.txt`), so this single run does not show that per-layer is better there. The global threshold chooses different sparsity per layer (at 90% overall: conv1 11%, conv2 63%, fc1 91%, fc2 76%). It cuts deep into the over-parameterised fc1 and spares the small, sensitive conv1, whose 288 weights all matter. Per-layer pruning forces 90% of conv1 away too, and accuracy right after pruning collapses to 0.16 (0.11 at 95%, about chance level).
- **Structured pruning** removes whole units. Removing 50% of units removes 75% of parameters, because fc1 shrinks in both dimensions (32 instead of 64 channels in, 156 instead of 312 neurons out). After fine-tuning it is 0.3-0.5 points below the two references, which is close to the noise level.

## 3. Latency and storage: dense vs sparse

| model | test acc | non-zero params | dense MACs | non-zero MACs | b1 dense, ms | b1 CSR fc1, ms | b64 dense, ms | b64 CSR fc1, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.9184 | 1,000,690 | 4.82M | 4.82M | 0.592 | 1.460 | 10.95 | 14.16 |
| unstructured 90% | 0.9267 | 100,446 | 4.82M | 1.64M | 0.399 | 0.370 | 11.03 | 10.00 |
| unstructured 95% | 0.9206 | 50,432 | 4.82M | 1.09M | 0.555 | 0.280 | 11.20 | 10.48 |
| structured 10% | 0.9251 | 817,189 | 3.97M | 3.97M | 0.318 | – | 10.61 | – |
| structured 25% | 0.9236 | 563,608 | 2.75M | 2.75M | 0.316 | – | 8.12 | – |
| structured 50% | 0.9226 | 251,134 | 1.26M | 1.26M | **0.172** | – | **5.56** | – |

| model | dense .pt | dense .pt + gzip | CSR, int64 indices | CSR, int32 indices |
|---|---:|---:|---:|---:|
| baseline | 4.01 MB | 3.73 MB | 12.01 MB | 8.01 MB |
| unstructured 90% | 4.01 MB | 0.67 MB | 1.21 MB | **0.81 MB** |
| unstructured 95% | 4.01 MB | 0.44 MB | 0.61 MB | **0.41 MB** |
| structured 50% | **1.01 MB** | 0.94 MB | 3.02 MB | 2.01 MB |

"CSR fc1" runs fc1 as a CSR sparse × dense matmul (outputs checked against the dense model, max diff < 1e-4); the convolutions stay dense.

**Storage.** A pruned model stored densely is exactly as large as the original (4.01 MB): zeros cost 4 bytes like any other float. Storage only shrinks with a sparse format or compression. CSR stores each non-zero as a value plus a column index (4 + 4 bytes with int32, 4 + 8 bytes with PyTorch's default int64), so it pays off only above 50% sparsity with int32 indices (67% with int64). On the dense baseline, CSR is 2-3x **larger**. At 90-95% sparsity CSR is 5-10x smaller than dense, and gzip of the dense file gives a similar result, since long runs of zeros compress well.

**Latency — why unstructured sparsity rarely speeds up dense CPU kernels:**

1. **Dense kernels do not skip zeros.** oneDNN/MKL compute every multiply, whether the weight is 0 or not. Unstructured 90% has 3x fewer non-zero MACs, yet its dense latency at batch 64 is the same as the baseline (11.0 vs 10.95 ms). The batch-1 values for dense models differ by up to ±0.2 ms between rows that do identical work, which is measurement noise, not a speed-up.
2. **Sparse kernels have overhead.** CSR needs an indirect load per non-zero (gather through the index), breaks SIMD vectorisation and has poor cache locality. At 0% sparsity the CSR fc1 is 2.5x slower than dense at batch 1. Break-even is far above 50% sparsity; only at 90-95% does it beat dense, and only in fc1.
3. **The sparse layer is not where the time goes.** Pruning removed 91% of fc1, but fc1 is only 20% of the MACs; conv2 (75% of MACs) is only 63% sparse and still runs dense. So even the CSR version at 95% gains just 5% at batch 64 (Amdahl's law).
4. **Memory-bound vs compute-bound.** At batch 1, fc1 is a matrix-vector product limited by reading 3.9 MB of weights. CSR reads 0.4-0.8 MB instead, which is the one case where unstructured sparsity does pay: 0.28 ms vs ~0.4-0.6 ms. At batch 64 the same weights are reused 64 times, the layer becomes compute-bound, and the advantage disappears.

**Structured pruning gives real speed-ups** on ordinary dense kernels, because the tensors themselves are smaller: 50% filters → 3.8x fewer MACs, **2x faster at batch 64 and at least 2.4x at batch 1** (0.17 ms vs 0.41 ms, the fastest baseline measurement), 4x smaller file, with no special format and no special runtime. Hardware with 2:4 structured-sparsity support (NVIDIA Ampere+) is the middle ground.

## 4. Knowledge distillation

- Teacher: the oversized baseline (frozen).
- Student: `CNN(16, 32, 64)` = conv 1→16, conv 16→32, fc 1568→64, fc 64→10, **105,866 parameters** (9.5x fewer).
- Loss: `alpha · CE(student, labels) + (1 − alpha) · T² · KL`, with T = 4 and alpha = 0.5. The KL term is `F.kl_div(log_softmax(s/T), softmax(t/T))`, i.e. KL(p_teacher ‖ p_student): the teacher's softened distribution is the target, as in Hinton et al. The T² factor keeps the gradient of the soft term on the same scale as the CE term.
- The teacher's logits for the 55k training images are computed once and stored next to the images.
- Both students start from identical initial weights, see the same batch order and train for 10 epochs with Adam 1e-3.

| model | test acc | params | size | MACs | latency b1 | latency b64 |
|---|---:|---:|---:|---:|---:|---:|
| teacher | 0.9184 | 1,000,690 | 3,912 KB | 4.82M | 0.83 ms | 12.11 ms |
| student, labels only | 0.9080 | 105,866 | 417 KB | 1.12M | 0.15 ms | 6.35 ms |
| **student, distilled** | **0.9100** | 105,866 | 417 KB | 1.12M | 0.13 ms | 5.43 ms |

Logs: `results/distill_log.txt`. The two students have identical architecture, so their latency differences are noise; the comparison that matters is accuracy.

The distilled student is **0.2 points better** than the same network trained on labels only, and 0.8 points behind a teacher that is 9.5x larger, 4.3x more MACs and about 2x slower at batch 64. The soft targets carry the teacher's knowledge of which classes look alike (shirt / T-shirt / pullover / coat), which hard labels do not. The gain is modest because a 106k-parameter CNN is already strong on Fashion-MNIST, and 0.2 points is about the size of seed-to-seed variation. A fair claim from a single seed is "distillation did not hurt and helped slightly", not a definite improvement. The teacher's logits cost one extra forward pass over the training set (0.27T MACs, +14% training compute).

## 5. Summary by efficiency pillar (Ch. 9)

| model (test acc) | **Data**: training signal | **Model**: params (non-zero) | size dense / CSR | **Compute**: MACs per image (non-zero) | training MACs | latency b1 / b64 | **Energy**: J per 1k inferences* |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline (0.9184) | 55k labels, 8 epochs | 1,000,690 | 4.01 / 8.01 MB | 4.82M | 6.36T | 0.59 / 10.95 ms | 2.71 |
| unstructured 90% (0.9267) | baseline + 3 fine-tune epochs | 1,000,690 (100,446) | 4.01 / **0.81 MB** | 4.82M (1.64M) | +2.39T | 0.40 / 11.03 ms | 2.74 |
| structured 50% (0.9226) | baseline + 3 fine-tune epochs | 251,134 | 1.01 MB | 1.26M | +0.62T | 0.17 / 5.56 ms | 1.39 |
| student, labels (0.9080) | 55k labels, 10 epochs | 105,866 | 0.42 MB | 1.12M | 1.84T | 0.15 / 6.35 ms | 1.38 |
| student, distilled (0.9100) | 55k labels + teacher soft labels, 10 epochs | 105,866 | **0.42 MB** | 1.12M | 2.11T (incl. teacher pass) | 0.13 / 5.43 ms | 1.19 |

\*CodeCarbon on 30,000 test images at batch 64. There is no RAPL counter in the VM, so these are model-based estimates, not measurements. The CPU power reported by CodeCarbon is not constant: it ranges from 5.3 to 11.2 W between rows (`energy_cpu_power_w` in `results/summary.json`; the 6.6 W in `results/summary.md` is the baseline row only). The total energy divided by run time is nearly the same in every row (17.5-17.9 W), so the energy column mostly repeats the run time and carries the same noise. The two students have the same architecture and still differ by 14%, so gaps of this size mean nothing. Training MACs ≈ 3 × forward MACs × samples.

**Conclusion.**

- **Data:** distillation reuses the same 55k images but extracts more signal from them (soft labels), at no labelling cost. The gain here is 0.2 points, which is within the noise of a single run.
- **Model:** all three methods cut the parameter count 4-10x at ≤ 1 point accuracy loss. The original network was heavily over-parameterised in fc1.
- **Compute and energy:** only methods that shrink the dense tensors (structured pruning, a smaller student) reduce MACs on real hardware. Unstructured pruning reduces non-zero MACs 3x on paper, but nothing in time or energy with dense kernels.

For deployment on a CPU there are two good choices, both about 2x faster than the baseline at batch 64 and with no special format needed. The **student** has the smallest file (0.42 MB, 9.5x smaller) at 0.91 accuracy. **Structured 50%** is 1.3 points more accurate at 1 MB. These measurements do not separate them on batch-64 latency (5.4-6.3 ms for the two students vs 5.6 ms) or energy (1.19-1.38 J vs 1.39 J). They also do not show that the distilled student is faster or more efficient than the plain one: the architecture is identical and the 14% differences are noise. Distillation can only change accuracy. Unstructured 90% is the right tool when **storage or download size** is the constraint (0.81 MB in CSR, best accuracy of all), not latency.
