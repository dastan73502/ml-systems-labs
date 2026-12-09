Quantized backend: `fbgemm` (x86 CPU). 2 threads, torch 2.15.0+cu132. Latency = median of 300 (batch 1) / 100 (batch 64) calls after warm-up.

| variant | test acc | size, KB | latency b1, ms | latency b64, ms |
|---|---:|---:|---:|---:|
| baseline (fp32) | 0.9184 | 3912 | 0.389 | 9.89 |
| pruned: structured 50% (fp32) | 0.9226 | 984 | 0.165 | 3.90 |
| distilled student (fp32) | 0.9100 | 417 | 0.109 | 4.10 |
| baseline + dynamic int8 | 0.9186 | 1038 | 0.316 | 9.00 |
| baseline + static int8 | 0.9161 | 993 | 0.257 | 4.89 |
| pruned + static int8 | 0.9233 | 258 | 0.206 | 3.56 |
| pruned + dynamic int8 | 0.9220 | 264 | 0.146 | 5.14 |
| distilled + static int8 | 0.9075 | 114 | 0.175 | 2.88 |
| distilled + dynamic int8 | 0.9106 | 122 | 0.153 | 4.43 |

Static quantization of the baseline with different 500-image calibration sets:

| calibration data | test acc |
|---|---:|
| random_train | 0.9161 |
| one_class | 0.9156 |
| noise | 0.9163 |
| dark | 0.8534 |
