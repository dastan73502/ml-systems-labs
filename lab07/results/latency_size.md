| model | test acc | non-zero params | dense MACs | non-zero MACs | latency b1 dense, ms | latency b1 CSR fc1, ms | latency b64 dense, ms | latency b64 CSR fc1, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.9184 | 1,000,690 | 4.82M | 4.82M | 0.592 | 1.460 | 10.95 | 14.16 |
| pruned_global_90 | 0.9267 | 100,446 | 4.82M | 1.64M | 0.399 | 0.370 | 11.03 | 10.00 |
| pruned_global_95 | 0.9206 | 50,432 | 4.82M | 1.09M | 0.555 | 0.280 | 11.20 | 10.48 |
| structured_10 | 0.9251 | 817,189 | 3.97M | 3.97M | 0.318 | – | 10.61 | – |
| structured_25 | 0.9236 | 563,608 | 2.75M | 2.75M | 0.316 | – | 8.12 | – |
| structured_50 | 0.9226 | 251,134 | 1.26M | 1.26M | 0.172 | – | 5.56 | – |

| model | dense .pt, MB | dense .pt gzip, MB | CSR int64 idx, MB | CSR int32 idx, MB |
|---|---:|---:|---:|---:|
| baseline | 4.01 | 3.73 | 12.01 | 8.01 |
| pruned_global_90 | 4.01 | 0.67 | 1.21 | 0.81 |
| pruned_global_95 | 4.01 | 0.44 | 0.61 | 0.41 |
| structured_10 | 3.27 | 3.05 | 9.81 | 6.54 |
| structured_25 | 2.26 | 2.10 | 6.77 | 4.51 |
| structured_50 | 1.01 | 0.94 | 3.02 | 2.01 |
