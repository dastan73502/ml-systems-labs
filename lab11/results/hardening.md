## Corruption tests (test split, 14,653 rows)

| corruption | level | acc before | F1 before | AUC before | acc after | F1 after | AUC after |
|---|---:|---:|---:|---:|---:|---:|---:|
| numeric_noise | 0 | 0.8436 | 0.6997 | 0.9142 | 0.8436 | 0.6997 | 0.9142 |
| numeric_noise | 0.05 | 0.8447 | 0.6996 | 0.9137 | 0.8447 | 0.6996 | 0.9137 |
| numeric_noise | 0.1 | 0.8436 | 0.6968 | 0.9127 | 0.8436 | 0.6968 | 0.9127 |
| numeric_noise | 0.2 | 0.8413 | 0.6906 | 0.9090 | 0.8413 | 0.6906 | 0.9090 |
| numeric_noise | 0.5 | 0.8168 | 0.6569 | 0.8773 | 0.8168 | 0.6569 | 0.8773 |
| missing | 0 | 0.8436 | 0.6997 | 0.9142 | 0.8436 | 0.6997 | 0.9142 |
| missing | 0.1 | 0.8352 | 0.6923 | 0.9078 | 0.8352 | 0.6923 | 0.9078 |
| missing | 0.2 | 0.8216 | 0.6776 | 0.9008 | 0.8216 | 0.6776 | 0.9008 |
| missing | 0.3 | 0.8084 | 0.6658 | 0.8946 | 0.8084 | 0.6658 | 0.8946 |
| missing | 0.5 | 0.7748 | 0.6345 | 0.8811 | 0.7748 | 0.6345 | 0.8811 |
| format | 0 | 0.8436 | 0.6997 | 0.9142 | 0.8436 | 0.6997 | 0.9142 |
| format | 0.1 | 0.8408 | 0.6919 | 0.9093 | 0.8436 | 0.6997 | 0.9142 |
| format | 0.2 | 0.8357 | 0.6813 | 0.9043 | 0.8436 | 0.6997 | 0.9142 |
| format | 0.3 | 0.8381 | 0.6833 | 0.9007 | 0.8436 | 0.6997 | 0.9142 |
| format | 0.5 | 0.8266 | 0.6576 | 0.8892 | 0.8436 | 0.6997 | 0.9142 |

## Error slices (clean test split, overall error rate 0.1564, slices with n >= 200)

Worst 12 slices by error rate:

| feature | value | n | base rate | error rate | F1 | FNR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| relationship | Wife | 688 | 0.456 | 0.320 | 0.708 | 0.150 | 0.463 |
| marital-status | Married-civ-spouse | 6659 | 0.449 | 0.287 | 0.720 | 0.178 | 0.376 |
| relationship | Husband | 5887 | 0.453 | 0.285 | 0.723 | 0.180 | 0.372 |
| occupation | Protective-serv | 279 | 0.294 | 0.280 | 0.606 | 0.268 | 0.284 |
| age_bin | [55, 65) | 1437 | 0.315 | 0.243 | 0.669 | 0.223 | 0.252 |
| hours_bin | [50, 100) | 2844 | 0.423 | 0.233 | 0.750 | 0.176 | 0.275 |
| age_bin | [45, 55) | 2635 | 0.395 | 0.228 | 0.744 | 0.159 | 0.274 |
| occupation | Craft-repair | 1875 | 0.221 | 0.220 | 0.565 | 0.354 | 0.182 |
| occupation | Transport-moving | 686 | 0.197 | 0.219 | 0.472 | 0.504 | 0.149 |
| workclass | Self-emp-inc | 500 | 0.584 | 0.218 | 0.828 | 0.099 | 0.385 |
| age_bin | [35, 45) | 3642 | 0.332 | 0.207 | 0.717 | 0.211 | 0.205 |
| education | Assoc-voc | 615 | 0.257 | 0.203 | 0.640 | 0.297 | 0.171 |

Worst 8 slices by F1 (slices with >= 30 positives):

| feature | value | n | base rate | error rate | F1 | FNR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| education | 10th | 428 | 0.079 | 0.079 | 0.190 | 0.882 | 0.010 |
| occupation | Handlers-cleaners | 611 | 0.065 | 0.064 | 0.316 | 0.775 | 0.014 |
| occupation | Other-service | 1496 | 0.043 | 0.047 | 0.327 | 0.734 | 0.016 |
| occupation | Machine-op-inspct | 888 | 0.143 | 0.170 | 0.394 | 0.614 | 0.096 |
| occupation | Farming-fishing | 429 | 0.121 | 0.110 | 0.420 | 0.673 | 0.032 |
| relationship | Unmarried | 1572 | 0.060 | 0.048 | 0.465 | 0.653 | 0.009 |
| occupation | Transport-moving | 686 | 0.197 | 0.219 | 0.472 | 0.504 | 0.149 |
| marital-status | Never-married | 4854 | 0.045 | 0.034 | 0.516 | 0.599 | 0.007 |
