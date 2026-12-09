"""Task 4: export to ONNX, check numerical agreement (max abs diff <= 1e-4) and measure ONNX Runtime latency."""
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from qcommon import QMODELS, RESULTS, latency_ms, load_model, load_tensors, write_json

TOL = 1e-4


def export(model, path):
    model.eval()
    kwargs = dict(input_names=["image"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:    # torch >= 2.5 defaults to the dynamo exporter; keep the TorchScript exporter for dynamic_axes
        torch.onnx.export(model, (torch.randn(1, 1, 28, 28),), str(path), dynamo=False, **kwargs)
    except TypeError:   # older torch (e.g. 2.3) has no `dynamo` argument
        torch.onnx.export(model, (torch.randn(1, 1, 28, 28),), str(path), **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))


def ort_latency_ms(sess, batch, warmup=20, reps=300):
    x = np.random.randn(batch, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"image": x})
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


def main():
    x_test, _ = load_tensors()["test"]
    x = x_test[:1000]
    rows = []
    for name in ("baseline", "student_distilled", "structured_50"):
        model = load_model(name)
        path = QMODELS / f"{name}.onnx"
        export(model, path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = torch.get_num_threads()
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = model(x).numpy()
        out = sess.run(None, {"image": x.numpy()})[0]
        diff = float(np.abs(ref - out).max())
        row = {"model": name, "onnx_bytes": path.stat().st_size, "max_abs_diff_1000_imgs": diff,
               "within_tol": diff <= TOL, "same_argmax": float((ref.argmax(1) == out.argmax(1)).mean()),
               "torch_ms_b1": latency_ms(model, 1, reps=300), "ort_ms_b1": ort_latency_ms(sess, 1),
               "torch_ms_b64": latency_ms(model, 64, reps=100), "ort_ms_b64": ort_latency_ms(sess, 64, reps=100)}
        assert row["within_tol"], f"{name}: ONNX output differs by {diff}"
        rows.append(row)
        print(row, flush=True)
    write_json("onnx.json", {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "opset": 17, "rows": rows})
    lines = [f"ONNX opset 17, onnxruntime {ort.__version__}, CPUExecutionProvider, "
             f"{torch.get_num_threads()} intra-op threads. Agreement checked on 1,000 test images.", "",
             "| model | .onnx size, KB | max abs diff vs PyTorch | <= 1e-4 | same top-1 | PyTorch b1, ms | ORT b1, ms "
             "| PyTorch b64, ms | ORT b64, ms |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['onnx_bytes'] / 1024:.0f} | {r['max_abs_diff_1000_imgs']:.2e} | "
                     f"{'yes' if r['within_tol'] else 'NO'} | {r['same_argmax']:.1%} | {r['torch_ms_b1']:.3f} | "
                     f"{r['ort_ms_b1']:.3f} | {r['torch_ms_b64']:.2f} | {r['ort_ms_b64']:.2f} |")
    (RESULTS / "onnx.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
