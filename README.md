# ML Systems Labs

Python 3.11.8

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lab 01

```
cd lab01
python src/print_versions.py
python src/train_baseline.py
python src/measure.py
python src/budget.py
```

## Lab 02

```
cd lab02
python src/check_forward.py
python src/grad_check.py
python src/train.py
python src/timing.py
```

## Lab 03

Uses its own versions (torch 2.14.1), so install them in a separate environment.

```
cd lab03
pip install -r requirements.txt
python src/cost.py
python src/train.py
python src/plot.py
```

## Lab 05

Uses its own versions (PyTorch 2.15), so install them in a separate environment.

```
cd lab05
pip install -r requirements.txt
python src/gradcheck.py
python src/train_moons.py
python src/exec_modes.py
python src/contiguity.py
```

## Lab 06

Uses its own versions (PyTorch 2.15), so install them in a separate environment.

```
cd lab06
pip install -r requirements.txt
python src/train.py
python src/profile_epoch.py
python src/profile_epoch.py --set data.num_workers=2
python src/studies.py all
```

## Lab 07

Uses its own versions (PyTorch 2.15), so install them in a separate environment.

`pruned_global_95.pt`, `structured_10.pt` and `structured_25.pt` are not in git. On a fresh clone run `prune.py` before `latency_size.py`: it creates them, but repeats all fine-tuning runs and overwrites the saved pruning results.

```
cd lab07
pip install -r requirements.txt
python src/baseline.py
python src/prune.py
python src/latency_size.py
python src/distill.py
python src/summary.py
```

## Lab 08

```
cd lab08
python src/manual_quant.py
python src/ptq.py
python src/export_onnx.py
python src/compare.py
```

## Lab 09

```
cd lab09
python src/latency.py
python src/scaling.py throughput
python src/scaling.py threads
python src/roofline.py
python src/runtimes.py
python src/energy.py
```

## Lab 10

```
cd lab10
pip install -r requirements.txt
python scripts/build_artifacts.py      # needs torch, outputs are committed
uvicorn service.app:app --port 8000
python -m pytest
python loadtest/run_loadtest.py
python scripts/simulate_drift.py
```

## Lab 11

```
cd project && python data_pipeline.py --raw-csv ../data/adult-all.csv && cd ..
cd lab11
python src/fgsm.py
python src/corrupt.py
python src/fairness.py
python src/harden.py
python src/bitflip.py
```

## Individual project

```
cd project
python data_pipeline.py                # or --raw-csv adult-all.csv
python train_baseline.py
uvicorn serve:app --port 8001
python -m pytest tests
```
