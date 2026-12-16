## Summary

| model | accuracy | F1 | DPD sex | EOD sex | DPD race | EOD race |
|---|---:|---:|---:|---:|---:|---:|
| deployed project model, uses sex/race (thr 0.41) | 0.8436 | 0.6997 | 0.2527 | 0.1379 | 0.2186 | 0.2768 |
| no sex/race features (thr 0.38) | 0.8456 | 0.6977 | 0.2419 | 0.1289 | 0.1773 | 0.1315 |
| reweighting sex x label (thr 0.36) | 0.8431 | 0.6927 | 0.1698 | 0.0662 | 0.2003 | 0.1989 |
| per-sex thresholds Female 0.265, Male 0.385 | 0.8415 | 0.6949 | 0.2060 | 0.0985 | 0.1908 | 0.1315 |

## deployed project model, uses sex/race (thr 0.41)

| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| sex | Female | 4917 | 0.111 | 0.920 | 0.113 | 0.651 | 0.047 |
| sex | Male | 9736 | 0.304 | 0.805 | 0.366 | 0.782 | 0.185 |
| race | Amer-Indian-Eskimo | 146 | 0.096 | 0.897 | 0.103 | 0.500 | 0.061 |
| race | Asian-Pac-Islander | 445 | 0.252 | 0.818 | 0.321 | 0.777 | 0.168 |
| race | Black | 1433 | 0.124 | 0.906 | 0.129 | 0.644 | 0.057 |
| race | Other | 105 | 0.105 | 0.895 | 0.133 | 0.636 | 0.074 |
| race | White | 12524 | 0.255 | 0.836 | 0.301 | 0.769 | 0.141 |

## no sex/race features (thr 0.38)

| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| sex | Female | 4917 | 0.111 | 0.921 | 0.111 | 0.645 | 0.044 |
| sex | Male | 9736 | 0.304 | 0.807 | 0.353 | 0.763 | 0.173 |
| race | Amer-Indian-Eskimo | 146 | 0.096 | 0.863 | 0.178 | 0.714 | 0.121 |
| race | Asian-Pac-Islander | 445 | 0.252 | 0.834 | 0.301 | 0.768 | 0.144 |
| race | Black | 1433 | 0.124 | 0.899 | 0.140 | 0.655 | 0.067 |
| race | Other | 105 | 0.105 | 0.905 | 0.124 | 0.636 | 0.064 |
| race | White | 12524 | 0.255 | 0.839 | 0.288 | 0.749 | 0.130 |

## reweighting sex x label (thr 0.36)

| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| sex | Female | 4917 | 0.111 | 0.899 | 0.158 | 0.757 | 0.084 |
| sex | Male | 9736 | 0.304 | 0.815 | 0.328 | 0.736 | 0.150 |
| race | Amer-Indian-Eskimo | 146 | 0.096 | 0.890 | 0.151 | 0.714 | 0.091 |
| race | Asian-Pac-Islander | 445 | 0.252 | 0.798 | 0.315 | 0.723 | 0.177 |
| race | Black | 1433 | 0.124 | 0.897 | 0.144 | 0.667 | 0.070 |
| race | Other | 105 | 0.105 | 0.895 | 0.114 | 0.545 | 0.064 |
| race | White | 12524 | 0.255 | 0.838 | 0.287 | 0.744 | 0.131 |

## per-sex thresholds Female 0.265, Male 0.385

| attribute | group | n | base rate | accuracy | positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| sex | Female | 4917 | 0.111 | 0.906 | 0.143 | 0.722 | 0.071 |
| sex | Male | 9736 | 0.304 | 0.809 | 0.349 | 0.760 | 0.170 |
| race | Amer-Indian-Eskimo | 146 | 0.096 | 0.863 | 0.178 | 0.714 | 0.121 |
| race | Asian-Pac-Islander | 445 | 0.252 | 0.820 | 0.315 | 0.768 | 0.162 |
| race | Black | 1433 | 0.124 | 0.896 | 0.151 | 0.689 | 0.075 |
| race | Other | 105 | 0.105 | 0.905 | 0.124 | 0.636 | 0.064 |
| race | White | 12524 | 0.255 | 0.835 | 0.296 | 0.758 | 0.138 |

\* fewer than 100 test rows: shown, but not used for DPD/EOD.
