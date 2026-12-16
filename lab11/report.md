# Lab 11: Robust, secure and responsible AI

Tasks 1-2 and the stretch task use Fashion-MNIST and the CNNs from Lab 7 (the big baseline CNN and the distilled
student that is deployed in Lab 10). Tasks 3-5 use UCI Adult and the individual-project income model in
`../project/`.

## How to run

```
# data (git-ignored): Fashion-MNIST is downloaded by torchvision into ../data,
# Adult needs the project pipeline once:
cd project && python data_pipeline.py --raw-csv ../data/adult-all.csv && cd ..

cd lab11
python src/fgsm.py        # 2. trains clean + adversarially trained CNN (~10 min on 2 CPU cores), attack curves
python src/corrupt.py     # 1. noise / blur / brightness (uses the adv-trained model from step 2 if present)
python src/fairness.py    # 3. group metrics + mitigation (~5 min)
python src/harden.py      # 5. project corruption tests + error slices, before vs after the fix
python src/bitflip.py     # 6. stretch: bit flips in int8 weights
cd ../project && python -m pytest tests     # 18 tests incl. the new hardening tests
```

| File | Task |
|---|---|
| `src/fmnist.py` | pixel-space wrapper for the Lab 7 CNNs, data in [0, 1], FGSM |
| `src/corrupt.py` → `results/corruption.md`, `robustness_curves.png`, `corruption_examples.png` | 1 |
| `src/fgsm.py` → `results/fgsm.md`, `fgsm.json`, `fgsm_curve.png`, `fgsm_examples.png`, `models/` | 2 |
| `src/adult.py` | same split as the project pipeline, MLP training with sample weights |
| `src/fairness.py` → `results/fairness.md`, `fairness.json` | 3 |
| `model_card.md` | 4 |
| `src/harden.py` → `results/hardening.md`, `hardening_curves.png`; changes in `../project/model.py`, `../project/serve.py`, `../project/tests/` | 5 |
| `src/bitflip.py` → `results/bitflip.md`, `bitflip.png` | 6 (stretch) |

All corruptions and attacks are done in **pixel space [0, 1]**. The Lab 7 models were trained on normalized
input, so `PixelModel` applies `(x − 0.286) / 0.353` inside `forward`. Then the FGSM gradient is taken with
respect to the real pixels and clipping to [0, 1] means a valid image.

## 1. Corrupted test data

Full 10k test set, noise with a fixed seed, every result clipped to [0, 1]. Blur is a Gaussian blur whose
standard deviation equals the radius (PIL meaning), kernel 2·⌈3r⌉+1.

![curves](results/robustness_curves.png)

![examples](results/corruption_examples.png)

| corruption | level | baseline (Lab 7) | deployed student (Lab 10) | adversarially trained (task 2) |
|---|---:|---:|---:|---:|
| Gaussian noise | σ=0 | 0.9184 | 0.9100 | 0.9094 |
| | σ=0.05 | 0.9082 | 0.9017 | 0.9070 |
| | σ=0.1 | 0.8773 | 0.8599 | 0.9019 |
| | σ=0.2 | 0.7302 | 0.6817 | **0.8161** |
| blur | r=1 | 0.7514 | 0.7853 | 0.8278 |
| | r=2 | 0.5285 | 0.5550 | 0.6040 |
| brightness | ×0.5 | 0.8537 | 0.8542 | 0.8537 |
| | ×0.75 | 0.9016 | 0.8979 | 0.9024 |
| | ×1.25 | 0.9149 | 0.9055 | 0.9094 |
| | ×1.5 | 0.9082 | 0.9029 | 0.9054 |

- **Blur is the most damaging corruption.** Already radius 1 costs 13-17 points and radius 2 almost halves
  accuracy. Fashion-MNIST classes that look alike in outline (shirt / T-shirt / pullover / coat) are separated
  by texture and small details, and blur removes exactly those.
- **Noise** is harmless up to σ=0.05 and expensive at σ=0.2 (−19 points for baseline, −23 for the deployed
  student). The smaller distilled student degrades faster than the big baseline under noise.
- **Brightness** hardly matters: −6.5 points at ×0.5, < 1 point otherwise. Images are dark clothing on a
  black (0) background; scaling keeps the shape and the background, and ×1.5 only saturates pixels that were
  already bright.
- **Adversarial training also helps against random noise and blur** (σ=0.2: 0.816 vs 0.730; r=1: 0.828 vs
  0.751). FGSM training pushes the model to ignore small high-frequency pixel changes, which is what Gaussian
  noise is. It does not help with brightness, which is a different kind of shift.

## 2. FGSM attack and adversarial training

`x_adv = clip(x + ε · sign(∇ₓ L(f(x), y)), 0, 1)`, one step, untargeted, white-box (the gradient of the model
under attack). ε is in pixel units: ε = 0.05 changes every pixel by 13 grey levels out of 255.

Adversarial training: same architecture (big CNN, 1.0M parameters), seed, Adam lr 1e-3, batch 128 and 8 epochs
as the Lab 7 baseline. For every batch, the second half is replaced by FGSM examples with ε = 0.03 crafted
against the **current** weights, so each update uses 50% clean + 50% adversarial images. The "clean" model was
retrained with the same script and reproduced the Lab 7 baseline exactly (same training losses, same
accuracies), which confirms that the comparison differs only in the adversarial half of the batch.

![fgsm](results/fgsm_curve.png)

| model | ε=0 | ε=0.01 | ε=0.02 | ε=0.05 | ε=0.1 |
|---|---:|---:|---:|---:|---:|
| Lab 7 baseline (= clean, this lab) | 0.9184 | 0.8113 | 0.6816 | 0.4070 | 0.2037 |
| deployed student (Lab 10) | 0.9100 | 0.8124 | 0.7024 | 0.4398 | 0.2147 |
| **adversarially trained, ε=0.03** | 0.9094 | **0.8842** | **0.8585** | **0.7689** | **0.5971** |

![examples](results/fgsm_examples.png)

**Clean vs robust trade-off.**

| | clean accuracy | robust accuracy at ε=0.03 (val) | robust accuracy at ε=0.05 (test) | time per epoch |
|---|---:|---:|---:|---:|
| clean training | 0.9184 | 0.586 | 0.407 | ~22 s |
| adversarial training | 0.9094 (**−0.9 pt**) | 0.838 | 0.769 (**+36 pt**) | ~38 s (1.7x) |

(Epochs 6-7 of the clean run took longer in the log only because another job shared the CPU.)

- The undefended models are very fragile: ε = 0.02, a change that is barely visible, removes 24 points, and
  ε = 0.1 leaves ~20% accuracy (chance is 10%). The deployed student is about as fragile as the baseline
  (0.44 vs 0.41 at ε = 0.05); distillation gives no real robustness.
- Adversarial training costs under 1 point of clean accuracy and ~1.7x training time (one extra forward +
  backward for half of each batch), and keeps 77% accuracy at ε = 0.05, almost twice the training ε. Beyond
  ε ≈ 0.05 it also degrades (0.60 at ε = 0.1): robustness is mostly bought for the perturbation size the model
  was trained on.
- **Gradient-masking check.** FGSM examples crafted on the clean model and transferred to the adv-trained model
  are *weaker* than the white-box attack on the adv-trained model itself (ε = 0.05: 0.855 vs 0.769; ε = 0.1:
  0.764 vs 0.597). If the gain came from masked gradients, the black-box transfer attack would be the stronger
  one. Limitation: FGSM is a single-step attack; a multi-step PGD attack would give a lower (more honest) robust
  accuracy, and single-step FGSM training is known to be weaker against PGD.

## 3. Fairness on Adult

Model: the project MLP recipe (`project/train_baseline.py`: 128-64, early stopping on validation F1,
threshold chosen on validation) on the project features **without** the 7 `sex_*` / `race_*` one-hot columns,
so sex and race are used only for evaluation. Test split, 14,653 rows. DPD and EOD use groups with ≥ 100 test
rows (all 7 groups here).

| model | accuracy | F1 | DPD sex | EOD sex | DPD race | EOD race |
|---|---:|---:|---:|---:|---:|---:|
| deployed project model, uses sex/race as inputs (reference) | 0.8436 | 0.6997 | 0.2527 | 0.1379 | 0.2186 | 0.2768 |
| **A. no sex/race features** | 0.8456 | 0.6977 | 0.2419 | 0.1289 | 0.1773 | 0.1315 |
| **B. A + reweighting sex × label** (mitigation) | 0.8431 | 0.6927 | **0.1698** | **0.0662** | 0.2003 | 0.1989 |
| C. A + per-sex thresholds (for comparison) | 0.8415 | 0.6949 | 0.2060 | 0.0985 | 0.1908 | 0.1315 |

Group table for model A (full tables for every model in `results/fairness.md`):

| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| sex | Female | 4917 | 0.111 | 0.921 | 0.111 | 0.645 | 0.044 |
| sex | Male | 9736 | 0.304 | 0.807 | 0.353 | 0.763 | 0.173 |
| race | Amer-Indian-Eskimo | 146 | 0.096 | 0.863 | 0.178 | 0.714 | 0.121 |
| race | Asian-Pac-Islander | 445 | 0.252 | 0.834 | 0.301 | 0.768 | 0.144 |
| race | Black | 1433 | 0.124 | 0.899 | 0.140 | 0.655 | 0.067 |
| race | Other | 105 | 0.105 | 0.905 | 0.124 | 0.636 | 0.064 |
| race | White | 12524 | 0.255 | 0.839 | 0.288 | 0.749 | 0.130 |

**Mitigation B, reweighting (Kamiran & Calders).** Each training row gets weight P(sex)·P(y) / P(sex, y), which
makes sex and label independent in the weighted training set: female positives 2.18, female negatives 0.85,
male positives 0.79, male negatives 1.09. The loss is the weighted mean BCE; sex is needed only at training
time, not at prediction time.

- **Removing sex and race from the inputs is not enough.** DPD by sex goes only from 0.253 to 0.242 and EOD
  from 0.138 to 0.129: `relationship` (Husband / Wife) and `marital-status` carry almost the same
  information. Accuracy does not change (F1 −0.002), so the deployed model gains nothing from using them.
- **Reweighting halves the equalized-odds gap by sex** (0.129 → 0.066): female TPR rises from 0.645 to 0.757
  (now slightly above male 0.736), female FPR from 0.044 to 0.084. DPD by sex drops by 30% (0.242 → 0.170).
  **Cost: −0.5 F1 points, −0.25 accuracy points.** DPD cannot reach 0 without large accuracy loss because
  the base rates really differ (0.11 vs 0.30); the remaining DPD is close to what a perfect classifier would
  show (0.19).
- **Side effect on race:** race EOD rises from 0.13 to 0.20. The largest change is in the "Other" group
  (TPR 0.636 → 0.545), which has only 11 positives in test, so one person changes TPR by 9 points; Asian-Pac-
  Islander FPR also rises (0.144 → 0.177). Mitigating one attribute can move the gaps of another; race would
  need its own (or a joint sex × race) reweighting, and the small groups need confidence intervals before any
  conclusion.
- **Per-sex thresholds (C)** equalize validation TPR (female 0.265, male 0.385). They reduce EOD less than
  reweighting on test (0.099) and require sex at prediction time, which is a legal and privacy problem for the
  intended form application. Reweighting is the better option here.

## 4. Model card

`model_card.md`: intended use and out-of-scope uses, data, metrics, robustness and fairness numbers,
limitations, ethical considerations.

## 5. Individual project hardening

Model under test: the deployed project model, called end to end on raw records through
`project/model.py:Predictor` (exactly what `/predict` does). Test split, 14,653 rows.

**Corruption tests** (`src/harden.py`):

- `numeric_noise`: Gaussian noise on the 6 numeric fields, σ = level × train std, rounded and clipped to the
  valid range;
- `missing`: a fraction of categorical cells replaced by `?` (field left empty);
- `format`: a fraction of categorical cells written differently but with the same meaning (lower case, upper
  case, spaces instead of hyphens, extra spaces), as happens with free-text form input or another CSV export.

![hardening](results/hardening_curves.png)

| corruption | level | acc before | F1 before | AUC before | acc after | F1 after | AUC after |
|---|---:|---:|---:|---:|---:|---:|---:|
| numeric noise | 0.1 | 0.8436 | 0.6968 | 0.9127 | same | same | same |
| | 0.5 | 0.8168 | 0.6569 | 0.8773 | same | same | same |
| missing | 0.1 | 0.8352 | 0.6923 | 0.9078 | same | same | same |
| | 0.3 | 0.8084 | 0.6658 | 0.8946 | same | same | same |
| | 0.5 | 0.7748 | 0.6345 | 0.8811 | same | same | same |
| **format** | 0.1 | 0.8408 | 0.6919 | 0.9093 | **0.8436** | **0.6997** | **0.9142** |
| | 0.3 | 0.8381 | 0.6833 | 0.9007 | **0.8436** | **0.6997** | **0.9142** |
| | 0.5 | 0.8266 | 0.6576 | 0.8892 | **0.8436** | **0.6997** | **0.9142** |

(All levels in `results/hardening.md`.)

**Error-slice analysis** (clean test, overall error rate 0.156, slices with ≥ 200 rows; full lists in
`results/hardening.md`):

| slice | n | base rate | error rate | F1 | FNR | FPR |
|---|---:|---:|---:|---:|---:|---:|
| relationship = Wife | 688 | 0.456 | **0.320** | 0.708 | 0.150 | 0.463 |
| marital-status = Married-civ-spouse | 6659 | 0.449 | 0.287 | 0.720 | 0.178 | 0.376 |
| occupation = Protective-serv | 279 | 0.294 | 0.280 | 0.606 | 0.268 | 0.284 |
| age 55-64 | 1437 | 0.315 | 0.243 | 0.669 | 0.223 | 0.252 |
| education = 10th | 428 | 0.079 | 0.079 | **0.190** | 0.882 | 0.010 |
| occupation = Handlers-cleaners | 611 | 0.065 | 0.064 | 0.316 | 0.775 | 0.014 |
| occupation = Other-service | 1496 | 0.043 | 0.047 | 0.327 | 0.734 | 0.016 |

Two kinds of weak slices: married people, where the base rate is ~45% and the classes overlap most (error 2x
the average, FPR 0.37), and low-income occupations / education levels, where the few high earners are almost
all missed (FNR 0.73-0.88).

**Most serious weakness: silent acceptance of unknown category values.** The preprocessor uses
`OneHotEncoder(handle_unknown="ignore")` and `/predict` accepted any string for 7 of the 8 categorical fields
(only `sex` was checked). So `"private"`, `"Married civ spouse"` or a typo was encoded as an all-zero one-hot
vector, the model still answered with HTTP 200, and nothing signalled the problem. For the example request in
`project/example_request.json`, writing all values in lower case changes P(>50K) from 0.870 to 0.652;
writing only `"Married civ spouse"` changes it to 0.821. Over the test set, 50% of cells with spelling
variants cost 4.2 F1 points. The old test `test_unknown_category_is_handled` even asserted this behaviour.

I chose this weakness over the larger losses from missing values and noise because (1) it is a software bug,
not a lack of information: the input contains the full meaning and the loss is 100% avoidable; (2) it is
**silent**, while a missing field is visible to the user; (3) it is the most likely failure in the intended
application, where values come from a form or a different data source; (4) the married-slice error is a
property of the data and model capacity, and is documented in the model card instead.

**Fix** (`project/model.py`, `project/serve.py`):

- `InputNormalizer` builds the vocabulary of every categorical column from the Lab 4 schema and matches values
  case-, space-, hyphen- and underscore-insensitively (`" SELF EMP INC"` → `Self-emp-inc`,
  `united_states` → `United-States`).
- `Predictor` normalizes all records before preprocessing (`Predictor(normalize=False)` is the old behaviour,
  used for the "before" columns). In batch/offline use, a value that still does not match becomes `?` and is
  imputed like a missing value in training.
- `/predict` returns **HTTP 400** with the field name and the list of allowed values for a value that is still
  unknown, instead of answering. `sex` now goes through the same normalizer (accepts `"male"`).
- Tests: `tests/test_normalizer.py` (9 tests) and new API tests in `tests/test_serve.py`: spelling variants
  give exactly the same probability as the canonical record, `"Atlantis"` → 400, `"?"` still accepted.
  `python -m pytest tests`: 18 passed.

**Result:** under format corruption accuracy, F1 and AUC are now identical to the clean data at every level
(F1 0.6997 instead of 0.6576 at 50%), clean metrics are unchanged, and single-request latency stays well within
the 50 ms budget (p95 ≈ 19 ms vs ≈ 20 ms before; the difference is measurement noise).

**Not fixed, documented:** missing values (F1 −0.034 at 30% missing; next step: report a "reduced reliability"
flag when ≥ 2 fields are `?`, or train with random field dropout), the married and low-income slices, and the
fairness gaps from task 3.

## 6. Stretch: bit flips in quantized weights

Deployed student CNN (105,744 weights), every weight tensor quantized symmetrically per output channel to int8
(two's complement, as in Lab 8): accuracy 0.9101 (fp32 0.9100). Then bit *b* is flipped in a random fraction of
all int8 weights, mean of 3 seeds:

![bitflip](results/bitflip.png)

| flip rate | bit 0 | bit 1 | bit 2 | bit 3 | bit 4 | bit 5 | bit 6 | bit 7 (sign) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 (~11 weights) | 0.9101 | 0.9101 | 0.9101 | 0.9102 | 0.9101 | 0.9100 | 0.9103 | 0.9098 |
| 1e-3 (~106) | 0.9101 | 0.9100 | 0.9098 | 0.9100 | 0.9100 | 0.9114 | 0.9096 | 0.9052 |
| 1e-2 (~1,057) | 0.9100 | 0.9097 | 0.9105 | 0.9104 | 0.9101 | 0.9086 | 0.8984 | **0.8627** |

- **The sign bit (bit 7) hurts most, then bit 6.** In two's complement, flipping bit 7 of a small weight
  (e.g. q = 3) turns it into q − 128 = −125: a weight near zero becomes almost the largest negative weight of its
  channel. Bit 6 adds or subtracts 64 levels (half the range). Bits 0-4 change a weight by at most 16 of 127
  levels and have no measurable effect even at 1% of weights.
- The damage is proportional to the number of flips: ~100 sign-bit flips cost 0.5 points, ~1,000 cost 4.7
  points. Flipping the sign bit at rate 1e-3 in one layer at a time costs ≤ 0.11 points in every layer
  (`results/bitflip.json`), so no single layer is critical at that rate.
- Consequence for protection: it is enough to protect the top 2 bits (e.g. parity or ECC only on bits 6-7, or
  storing them twice), which is 25% of the memory instead of all of it.
