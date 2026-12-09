| | **Data** | **Model** | | | **Compute** | | | | **Energy** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| model (test acc) | training signal | params (non-zero) | size fp32 dense, MB | size CSR, MB | MACs/sample dense (non-zero) | training MACs | latency b1, ms | latency b64, ms | J per 1k inferences* |
| baseline (0.9184) | 55k hard labels, 8 epochs | 1,000,690 (1,000,690) | 4.01 | 8.01 | 4.82M (4.82M) | 6.36T | 0.592 | 10.95 | 2.71 |
| pruned_global_90 (0.9267) | baseline + 3 fine-tune epochs | 1,000,690 (100,446) | 4.01 | 0.81 | 4.82M (1.64M) | 2.39T | 0.399 | 11.03 | 2.74 |
| structured_50 (0.9226) | baseline + 3 fine-tune epochs | 251,134 (251,134) | 1.01 | 2.01 | 1.26M (1.26M) | 0.62T | 0.172 | 5.56 | 1.39 |
| student_plain (0.9080) | 55k hard labels, 10 epochs | 105,866 (105,866) | 0.42 | – | 1.12M (1.12M) | 1.84T | 0.149 | 6.35 | 1.38 |
| student_distilled (0.9100) | 55k hard + teacher soft labels (T=4), 10 epochs | 105,866 (105,866) | 0.42 | – | 1.12M (1.12M) | 2.11T | 0.129 | 5.43 | 1.19 |

Training MACs for pruned models are the fine-tune cost on top of the baseline (6.36T MACs). *CodeCarbon estimate, batch 64, CPU power model 6.6 W.
