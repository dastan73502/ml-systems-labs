# Model card: compact income classifier (individual project)

| | |
|---|---|
| model | `IncomeMLP` 107 → 128 → 64 → 1, ReLU, dropout 0.1, 22,145 parameters (`project/model.py`) |
| artifacts | `project/artifacts/model.pt` (91 KB) + `preprocessor.joblib` (13 KB) |
| version | project baseline (Lab 8), served by `project/serve.py` (Lab 10), input hardening added in Lab 11 |
| author | Dastan Zharylkassyn (ID 73502), ML Systems course, Vistula University, December 2026 |
| output | `p_over_50k` in [0, 1] and a label `>50K` / `<=50K` with the decision threshold 0.41 (chosen on validation F1) |

## Intended use

- **Course project / demo**: a small on-device model to study model size, latency, robustness and fairness.
- Intended setting from the proposal: a pre-screening form running on a laptop or phone CPU, where the record
  never leaves the device. The output is a *hint*, not a decision.

**Out of scope (do not use for):** any real decision about a person (credit, hiring, insurance, benefits,
housing, pricing), estimating anyone's actual income today, or any population other than the 1994 US census
sample. The label is a 1994 income threshold that is not inflation-adjusted, so it means something different
today.

## Data

- UCI Adult (1994 US Census extract), 48,842 rows, 14 attributes (6 numeric, 8 categorical), label
  `income > 50K` (24% positive).
- Processing: the Lab 4 pipeline (schema validation, stratified 70/30 split *before* any cleaning, train-only
  de-duplication, median/mode imputation, 1st/99th percentile clipping, scaling and one-hot fitted on train only,
  two derived features). 15% of train is used for early stopping and for the threshold; the test split
  (14,653 rows) is used only for the final numbers. Details: `lab04/data_card.md`, `project/results/data_manifest.json`.
- Known data issues: 1994 data; strong imbalance by sex (two thirds male) and race (85% White); small groups
  (Amer-Indian-Eskimo 146 and Other 105 rows in test) give noisy group metrics; `?` used for missing values in
  workclass, occupation and native-country.

## Metrics (test split, 14,653 rows)

| metric | value |
|---|---:|
| accuracy | 0.8436 |
| F1 (`>50K`) | 0.6997 (target ≥ 0.68; Lab 4 logistic regression 0.670) |
| ROC-AUC | 0.9142 |
| single-request latency (raw JSON → answer, CPU) | p95 ≈ 16-20 ms (target ≤ 50 ms) |
| size (model + preprocessor) | 104 KB (target ≤ 5 MB) |

### Robustness (Lab 11, `lab11/results/hardening.md`)

| corruption of the raw test records | F1 at mild level | F1 at 50% / strongest level |
|---|---:|---:|
| Gaussian noise on numeric fields, 0.1 / 0.5 std | 0.6968 | 0.6569 |
| categorical fields missing (`?`), 10% / 50% of cells | 0.6923 | 0.6345 |
| categorical spelling variants, 10% / 50% (before the Lab 11 fix) | 0.6919 | 0.6576 |
| categorical spelling variants, after the fix | 0.6997 | 0.6997 |

### Fairness (Lab 11, `lab11/results/fairness.md`; evaluated, not optimized)

| group | n | base rate | positive rate | TPR | FPR |
|---|---:|---:|---:|---:|---:|
| Female | 4,917 | 0.111 | 0.113 | 0.651 | 0.047 |
| Male | 9,736 | 0.304 | 0.366 | 0.782 | 0.185 |
| Black | 1,433 | 0.124 | 0.129 | 0.644 | 0.057 |
| White | 12,524 | 0.255 | 0.301 | 0.769 | 0.141 |

Demographic parity difference by sex 0.253, equalized odds difference by sex 0.138 (by race 0.219 and 0.277,
the race EOD is driven by the 146-row Amer-Indian-Eskimo group, TPR 0.50 from 14 positives).

## Limitations

- **Group disparities.** The model predicts `>50K` much more often for men (TPR 0.78 vs 0.65, FPR 0.19 vs 0.05).
  Part of the positive-rate gap mirrors the base rates in the 1994 data (0.30 vs 0.11), but the TPR gap means
  that high-earning women are missed more often.
- **The deployed model still takes `sex` and `race` as inputs.** Removing them barely changes accuracy
  (Lab 11 task 3: F1 0.6977 instead of 0.6997), but `relationship` (Husband/Wife) and `marital-status` act as
  proxies, so dropping the columns does not remove the disparity on its own. Reweighting reduced the sex EOD
  from 0.129 to 0.066 at −0.005 F1; it is not yet applied to the deployed artifact.
- **Weak slices**: married people (error rate 0.29, FPR 0.37), the 45-65 age range, and occupations with few
  positives such as Handlers-cleaners or Other-service (F1 ≈ 0.3, most high earners there are missed).
- **Missing fields hurt**: missing categorical values are replaced by the training mode, so with 30% of fields
  missing F1 drops by 0.034. The service does not tell the user that its answer is less reliable.
- **Out-of-distribution input**: values that are valid but rare (e.g. capital gain above the 99th percentile)
  are clipped to the training range; the model has no notion of uncertainty.
- Probabilities are not calibrated beyond what BCE training gives; the threshold is tuned for F1, not for a
  specific cost of errors.

## Ethical considerations

- Income prediction from demographic data can be used to discriminate (sex, race, age, country of origin,
  marital status are all inputs or proxies). This is the main reason why the model must stay out of real
  decisions.
- Privacy: the design keeps inference on the device and the service does not log raw attributes. The
  training data is public and anonymized, but it is still personal data about real people.
- Group metrics use the census categories for sex and race as given in 1994; they are coarse and do not
  describe people outside those categories.
- If the model were ever shown to end users, the output should be presented with its uncertainty and with a
  statement that it is based on 1994 US data.

## Changes in Lab 11 (hardening)

Categorical inputs are now normalized to the training vocabulary (case, spaces, hyphens and underscores do
not matter), and the REST service rejects values that are still unknown with HTTP 400 instead of silently
encoding them as all zeros. See `lab11/report.md`, section 5.
