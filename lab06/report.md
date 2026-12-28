# Lab 06: Training pipelines and project proposal

The CNN from Lab 3 (best test accuracy there, 0.8956) is moved into a reproducible training script driven by one YAML config, with checkpoints and MLflow tracking. The script is then used for profiling and for the `num_workers`, batch-size, scheduler/optimizer, gradient-accumulation and resume studies.

## How to run

```
cd lab06
pip install -r requirements.txt                       # separate environment, not the root one
python src/train.py                                   # one run with config.yaml
python src/train.py --set run_name=sgd optim.name=sgd optim.lr=0.05 scheduler.name=cosine train.epochs=10
python src/profile_epoch.py                           # task 2, num_workers=0
python src/profile_epoch.py --set data.num_workers=2
python src/studies.py all                             # tasks 3-7, each run is a separate process
python src/studies.py report                          # tables, plots, MLflow export
mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse the runs
```

| File | Task |
|---|---|
| `config.yaml` | 1. The single config object: seed, data, model, optimizer, scheduler, training, checkpoint, MLflow |
| `src/common.py` | config loading + `--set key=value` overrides, seeding, data, CNN, optimizer/scheduler factories |
| `src/train.py` | 1, 6, 7. Training loop, gradient accumulation, checkpoints, resume, MLflow logging |
| `src/profile_epoch.py` | 2. `torch.profiler` over one epoch |
| `src/studies.py` | 3-7. Studies, tables, plots, `results/mlflow_runs.csv` |
| `../project/proposal.md` | 8. Individual project proposal |

All numbers are from a 2-vCPU Linux VM (Intel Xeon, 2 intra-op threads), PyTorch 2.15.0, MLflow 3 (see `requirements.txt`). `mlflow.db`, `mlruns/` and `checkpoints/` are git-ignored; the MLflow runs are exported to `results/mlflow_runs.csv`, and every run also writes `results/runs/<run_name>.json` with its config, per-epoch history, throughput and peak memory.

## 1. YAML-driven pipeline

Everything a run depends on is in `config.yaml`. Command-line overrides use dotted keys (`--set optim.lr=0.05`), and an unknown key raises an error, so a typo cannot silently fall back to the default.

| concern | how it is handled |
|---|---|
| seed | `seed: 42` seeds `random`, NumPy and PyTorch, the train/val split and a dedicated `torch.Generator` for the DataLoader shuffle |
| checkpoints | after every epoch `checkpoints/<run>/epoch_NN.pt` and `last.pt` (written to a temp file, then renamed, so a crash cannot leave a half-written file). A checkpoint holds model, optimizer and scheduler state, the global RNG state, the DataLoader generator state, the history so far, the config and the MLflow run id |
| MLflow params | the whole config, flattened (`optim.lr`, `data.batch_size`, ...) |
| MLflow metrics | per epoch: train/val loss and accuracy, learning rate, epoch time, samples/s, optimizer steps; at the end: test loss/accuracy, peak RSS |
| MLflow artifacts | the resolved `config.yaml`, final `model.pt`, the run summary JSON |

MLflow 3 refuses the plain `./mlruns` file store, so the tracking backend is SQLite (`mlflow.db`) with artifacts in `mlruns/`.

Baseline run (`config.yaml` unchanged: Adam 1e-3, batch 128, 5 epochs): **val 0.8976, test 0.8925**. Lab 3 reached 0.8956 with a different initialisation seed; the difference is within seed-to-seed noise.

## 2. Profile of one epoch

`record_function` ranges around the four phases of each step; the epoch is profiled in 50-step windows (`torch.profiler.schedule`) because a single trace of all 430 steps did not fit in 7 GB of RAM. A `perf_counter` wall-clock split of the same epoch is reported next to it as a check. The table covers only the time inside the four phases. The whole profiled epoch took 151.1 s with 0 workers and 25.6 s with 2 workers; the rest is spent outside the phases, mostly by the profiler itself (collecting and summing the windows), so those wall times say nothing about training speed.

| Phase | num_workers=0, s | share | num_workers=2, s | share |
|---|---:|---:|---:|---:|
| data loading | 5.71 | **42.2%** | 1.29 | 6.7% |
| forward | 4.25 | 31.4% | 11.36 | 58.8% |
| backward | 3.28 | 24.2% | 6.16 | 31.9% |
| optimizer step | 0.30 | 2.2% | 0.51 | 2.7% |
| **sum** | **13.54** | | **19.33** | |

Full tables: `results/profile_workers0.md`, `results/profile_workers2.md`; top operators: `results/profile_*_top_ops.txt`.

- With `num_workers=0`, **data loading is the largest single phase (42%)**. torchvision's `FashionMNIST.__getitem__` converts every image to a PIL image, then `ToTensor` and `Normalize` run per sample in Python: the profiler shows 285,750 `aten::copy_`, 55,000 `aten::div` and 55,000 `aten::eq` calls for one epoch, i.e. several small tensor ops per image.
- Among the model phases, the forward pass costs more than the backward. The most expensive operator is `max_pool2d_with_indices` (17% of self CPU time), ahead of the convolutions (`mkldnn_convolution` 9%, `convolution_backward` 13%). The network is tiny (20k parameters), so its convolutions are cheap and memory-bound layers such as pooling and ReLU dominate.
- The optimizer step is only 2%: Adam on 20k parameters is a few vector operations.
- With 2 workers, loading almost disappears from the main process (it now only waits for ready batches), but forward and backward get **2.7x and 1.9x slower**. The worker processes run on the same two cores as the two intra-op threads, so the compute loses CPU time. The four phases together are slower (19.3 s vs 13.5 s). This is the result that task 3 explains.

## 3. num_workers

![workers](results/workers.png)

| num_workers | train epoch, s | train samples/s | loader alone, samples/s | val acc |
|---:|---:|---:|---:|---:|
| 0 | **9.3** | **5,898** | 15,838 | 0.8478 |
| 1 | 12.0 | 4,569 | 11,445 | 0.8478 |
| 2 | 11.4 | 4,811 | 21,966 | 0.8478 |
| 4 | 12.4 | 4,434 | 20,972 | 0.8478 |
| 8 | 12.0 | 4,585 | 20,195 | 0.8478 |

"Loader alone" iterates the DataLoader without the model. Validation accuracy is identical in every row: the shuffle order does not depend on the number of workers.

**The bottleneck is the CPU core count, not the loader design.** The machine has 2 cores. With `num_workers=0` the loader and the model share the main process, and loading is about 40% of the time (task 2). Adding workers moves loading to other processes, but they compete with the 2 intra-op threads for the same 2 cores, so the gain on loading is paid back in slower forward/backward. Training is fastest with 0 workers here.

- 1 worker is slower than 0 even for the loader alone (11.4k vs 15.8k samples/s). One worker does the same per-sample work as the main process, plus pickling every batch through shared memory.
- The loader alone scales up to 2 workers (22k samples/s, 1.4x over 0 workers) and then stays flat: 4 and 8 workers only add processes on 2 cores.
- On a laptop with 8 cores, or with a GPU doing the compute, 2-4 workers would hide the 42% loading time. The general rule is to stop adding workers when the GPU/compute side stops waiting, and never to go above the number of free cores.

## 4. Batch size

Adam 1e-3 for every batch size (no learning-rate scaling), 5 epochs, `num_workers=0`. Each run is a separate process, so the peak RSS (`ru_maxrss` on Linux, peak working set on Windows) belongs to that run alone.

![batch_size](results/batch_size.png)

| batch | throughput, samples/s | peak RSS, MB | val acc ep 5 | test acc ep 5 | optimizer steps |
|---:|---:|---:|---:|---:|---:|
| 32 | 4,095 | 1076 | 0.9028 | **0.9020** | 8,595 |
| 64 | 4,965 | 1076 | **0.9050** | 0.9006 | 4,300 |
| 128 | **5,177** | 1086 | 0.8976 | 0.8925 | 2,150 |
| 256 | 5,088 | 1144 | 0.8916 | 0.8881 | 1,075 |
| 512 | 5,053 | 1152 | 0.8814 | 0.8780 | 540 |

- **Throughput** rises from 32 to 128 (+26%), because per-batch Python overhead (DataLoader collate, optimizer step, kernel launches) is amortised over more samples. It is flat after 128: the work is now dominated by per-sample loading (42% of the step, task 2) and by the convolutions, which already keep both cores busy. Throughput is noisy: the same batch-256 configuration gave 5,088 samples/s here and 5,640 in section 6, so differences of about 10% or less are not reliable.
- **Memory:** about 1 GB of every run is the process itself (PyTorch, torchvision, MLflow). On top of that, activation memory grows with the batch: +76 MB from 32 to 512. For this 20k-parameter model the activations (16×28×28 and 32×14×14 maps per image) are what scales with the batch, not the weights.
- **Accuracy after 5 epochs falls as the batch grows** (0.902 → 0.878), because the number of optimizer steps falls 16x at the same learning rate. Batch 512 is not worse per step; it simply gets 540 updates instead of 8,595. A fair large-batch comparison would scale the learning rate (linear scaling rule) or train for the same number of steps.
- Best trade-off on this machine: batch 64-128, 96-100% of the peak throughput with the best accuracy for a fixed epoch budget.

## 5. Learning-rate schedules and optimizers

10 epochs per run, same seed and data order. SGD with momentum 0.9 and lr 0.05 is used for the schedule comparison. StepLR has step 4 and gamma 0.1, CosineAnnealingLR has T_max = 10 epochs, and ReduceLROnPlateau watches validation loss with factor 0.5 and patience 1. Adam uses lr 1e-3 with the same cosine schedule, so the optimizer is the only difference between `sgd_cosine` and `adam_cosine`.

![schedules](results/schedules.png)

| run | val acc ep 10 | best val acc | test acc | train loss ep 10 | lr in ep 10 |
|---|---:|---:|---:|---:|---:|
| SGD + StepLR | 0.9136 | 0.9136 (ep 10) | 0.9109 | 0.1761 | 5.0e-04 |
| SGD + Cosine | **0.9148** | **0.9148** (ep 10) | **0.9168** | **0.1570** | 1.2e-03 |
| SGD + ReduceLROnPlateau | 0.9060 | 0.9090 (ep 9) | 0.9028 | 0.1727 | 2.5e-02 |
| Adam + Cosine | 0.9058 | 0.9082 (ep 9) | 0.9013 | 0.2138 | 2.4e-05 |

- **Schedules:** both schedules that bring the learning rate down to a small value by the end (Step, Cosine) reach about 0.91 validation accuracy. The step schedule gives a visible jump right after its first drop at epoch 5. Cosine lowers the rate gradually and ends with the lowest training loss and the best test accuracy. ReduceLROnPlateau with patience 1 reduced the rate only once (epoch 8, to 0.025), because validation loss kept improving a little almost every epoch. It therefore trained most of the time at the full 0.05 and finished 1 point lower. Plateau-based schedules need a longer budget or a larger factor to act within 10 epochs.
- **Optimizers:** under the same 10-epoch budget and the same cosine schedule, SGD with momentum beats Adam by 1.5 points of test accuracy (0.9168 vs 0.9013) and reaches a lower training loss. Adam with lr 1e-3 starts slower here (0.848 vs 0.873 after epoch 1). Its learning rate is 50x smaller and its per-parameter normalisation does not compensate in so few steps. Adam's usual advantage is that it needs less tuning. SGD's lr 0.05 was chosen once and not tuned either.
- These are single-seed runs: differences of a few tenths of a point (Step vs Cosine) are within run-to-run noise, the 1.5-point gaps are not.

## 6. Gradient accumulation

Batch 256 directly vs batch 64 with 4 accumulation steps (loss divided by 4 before `backward()`, optimizer step every 4 micro-batches), Adam 1e-3, 5 epochs.

![grad_accum](results/grad_accum.png)

| epoch | train loss 256 | train loss 64x4 | val acc 256 | val acc 64x4 | optimizer steps |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.61749 | 0.61749 | 0.8552 | 0.8544 | 215 / 215 |
| 2 | 0.38184 | 0.38180 | 0.8692 | 0.8688 | 215 / 215 |
| 3 | 0.33850 | 0.33849 | 0.8696 | 0.8686 | 215 / 215 |
| 4 | 0.31142 | 0.31156 | 0.8860 | 0.8864 | 215 / 215 |
| 5 | 0.29369 | 0.29364 | 0.8916 | 0.8926 | 215 / 215 |
| test acc | | | 0.8881 | 0.8884 | |
| throughput | | | 5,640 samples/s | 5,187 samples/s | |

**Training behaviour is the same.** The `RandomSampler` draws one permutation of the 55,000 indices from the DataLoader generator, independent of the batch size. So with the same seed, four consecutive micro-batches of 64 are exactly the samples of one batch of 256, and the accumulated gradient equals the large-batch gradient. The epoch losses differ by at most 1.4e-4 (epoch 4: 0.31142 vs 0.31156), in the other epochs by less than 6e-5. The remaining differences come from the order of floating-point summation, plus one detail: the last group of the epoch (3×64 + 24 samples) weights its micro-batch means equally rather than by size. The model has no BatchNorm; with BatchNorm, accumulation would not be exact, because statistics would be computed over 64 samples instead of 256.

Throughput was 8% lower with accumulation (5,187 vs 5,640 samples/s), but this is within run-to-run noise: the same batch-256 configuration gave only 5,088 samples/s in section 4. These runs therefore do not show a speed cost. Accumulation is worth it when memory limits the batch size; it is not a way to gain speed.

## 7. Interrupt and resume

`train.interrupt_after_epoch: 3` makes the script write the epoch-3 checkpoint and then exit with code 3, like a crash. The second process starts with `checkpoint.resume: checkpoints/resume/epoch_03.pt`, restores model, optimizer, scheduler, RNG and DataLoader-generator state, and continues the same MLflow run (the run id is stored in the checkpoint). It is compared with an uninterrupted run of the same config.

![resume](results/resume.png)

| epoch | segment | val loss, uninterrupted | val loss, interrupted + resumed | abs diff |
|---:|---|---:|---:|---:|
| 1 | before crash | 0.438890 | 0.438890 | 0 |
| 2 | before crash | 0.353942 | 0.353942 | 0 |
| 3 | before crash | 0.323221 | 0.323221 | 0 |
| 4 | after resume | 0.310367 | 0.310367 | 0 |
| 5 | after resume | 0.285782 | 0.285782 | 0 |
| 6 | after resume | 0.269696 | 0.269696 | 0 |
| test acc | | 0.8949 | 0.8949 | |

The curves do not only continue smoothly: the resumed run is **bit-identical** to the uninterrupted one. This needs more than the model weights. Without the optimizer state, Adam's moment estimates would restart from zero and cause a jump in the loss. Without the DataLoader generator state, epochs 4-6 would see a different shuffle order than in the uninterrupted run.

## 8. Individual project proposal

[`../project/proposal.md`](../project/proposal.md): a compact income classifier (UCI Adult, reusing the Lab 4 pipeline) for on-device use. Success metric: test F1 ≥ 0.68. Constraints: p95 latency ≤ 50 ms per request including preprocessing, and ≤ 5 MB on disk. Planned optimization: distillation into a ≤ 5k-parameter MLP plus int8 quantization. The proposal still needs the instructor's approval.

## MLflow runs

`results/mlflow_runs.csv` lists the 19 runs of this lab (baseline, 5 × num_workers, 5 × batch size, 4 × schedule/optimizer, 2 × accumulation, resume reference, resumed run) with their parameters and final metrics.
