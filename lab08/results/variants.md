| variant | test acc | size, KB | size vs baseline | latency b1, ms | latency b64, ms | b64 speed-up |
|---|---:|---:|---:|---:|---:|---:|
| baseline (fp32) | 0.9184 | 3912 | 100.0% | 0.389 | 9.89 | 1.0x |
| pruned: structured 50% (fp32) | 0.9226 | 984 | 25.2% | 0.165 | 3.90 | 2.5x |
| distilled student (fp32) | 0.9100 | 417 | 10.6% | 0.109 | 4.10 | 2.4x |
| baseline + dynamic int8 | 0.9186 | 1038 | 26.5% | 0.316 | 9.00 | 1.1x |
| baseline + static int8 | 0.9161 | 993 | 25.4% | 0.257 | 4.89 | 2.0x |
| pruned + static int8 | 0.9233 | 258 | 6.6% | 0.206 | 3.56 | 2.8x |
| distilled + static int8 | 0.9075 | 114 | 2.9% | 0.175 | 2.88 | 3.4x |
| pruned + dynamic int8 | 0.9220 | 264 | 6.8% | 0.146 | 5.14 | 1.9x |
| distilled + dynamic int8 | 0.9106 | 122 | 3.1% | 0.153 | 4.43 | 2.2x |
