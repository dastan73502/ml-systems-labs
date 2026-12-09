ONNX opset 17, onnxruntime 1.29.0, CPUExecutionProvider, 2 intra-op threads. Agreement checked on 1,000 test images.

| model | .onnx size, KB | max abs diff vs PyTorch | <= 1e-4 | same top-1 | PyTorch b1, ms | ORT b1, ms | PyTorch b64, ms | ORT b64, ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline | 3910 | 9.54e-06 | yes | 100.0% | 0.548 | 0.184 | 10.44 | 2.45 |
| student_distilled | 415 | 6.68e-06 | yes | 100.0% | 0.125 | 0.041 | 4.38 | 0.82 |
| structured_50 | 982 | 6.68e-06 | yes | 100.0% | 0.105 | 0.035 | 5.27 | 0.80 |
