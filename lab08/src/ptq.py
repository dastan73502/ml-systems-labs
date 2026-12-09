"""Tasks 2, 3 and 5: post-training dynamic and static int8 quantization, alone and combined with
the pruned (structured 50%) and distilled models from Lab 7.

Dynamic: weights of nn.Linear stored in int8, activations quantized on the fly per batch.
Static: FX graph mode; observers record activation ranges on 500 random training images
(calibration), then conv + linear run as int8 kernels end to end.
"""
import copy

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from qcommon import (BACKEND, QMODELS, RESULTS, evaluate, latency_ms, load_model, load_tensors, loaders,
                     model_bytes, write_json)

CALIB_N = 500
SEED = 42


def dynamic_quant(model):
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quant(model, calib_x):
    m = copy.deepcopy(model).eval()
    example = (calib_x[:1],)
    prepared = prepare_fx(m, get_default_qconfig_mapping(BACKEND), example)
    with torch.no_grad():
        for i in range(0, len(calib_x), 100):
            prepared(calib_x[i:i + 100])
    return convert_fx(prepared)


def calibration_set(kind="random_train", n=CALIB_N):
    x, y = load_tensors()["train"]
    g = torch.Generator().manual_seed(SEED)
    if kind == "random_train":
        return x[torch.randperm(len(x), generator=g)[:n]]
    if kind == "one_class":                # 500 images of class 0 (T-shirt) only
        idx = (y == 0).nonzero().flatten()
        return x[idx[torch.randperm(len(idx), generator=g)[:n]]]
    if kind == "noise":                    # standard normal noise, never seen in deployment
        return torch.randn(n, 1, 28, 28, generator=g)
    if kind == "dark":                     # all-background images (normalized zeros)
        return torch.full((n, 1, 28, 28), (0 - 0.2860) / 0.3530)
    raise ValueError(kind)


def describe(name, model, test_loader, base=None):
    r = {"variant": name, "test_acc": evaluate(model, test_loader), "size_bytes": model_bytes(model),
         "latency_ms_b1": latency_ms(model, 1, reps=300), "latency_ms_b64": latency_ms(model, 64, reps=100)}
    print(r, flush=True)
    return r


def main():
    _, _, test_loader = loaders()
    calib = calibration_set()
    rows = []

    baseline = load_model("baseline")
    pruned = load_model("structured_50")
    distilled = load_model("student_distilled")
    rows.append(describe("baseline (fp32)", baseline, test_loader))
    rows.append(describe("pruned: structured 50% (fp32)", pruned, test_loader))
    rows.append(describe("distilled student (fp32)", distilled, test_loader))

    dq = dynamic_quant(baseline)
    rows.append(describe("baseline + dynamic int8", dq, test_loader))
    sq = static_quant(baseline, calib)
    rows.append(describe("baseline + static int8", sq, test_loader))
    pq = static_quant(pruned, calib)
    rows.append(describe("pruned + static int8", pq, test_loader))
    pdq = dynamic_quant(pruned)
    rows.append(describe("pruned + dynamic int8", pdq, test_loader))
    stq = static_quant(distilled, calib)
    rows.append(describe("distilled + static int8", stq, test_loader))
    sdq = dynamic_quant(distilled)
    rows.append(describe("distilled + dynamic int8", sdq, test_loader))

    for name, m in (("baseline_static_int8", sq), ("pruned_static_int8", pq), ("distilled_static_int8", stq)):
        torch.jit.save(torch.jit.trace(m, calib[:1]), QMODELS / f"{name}.pt")

    # Task 3: why the calibration subset must look like real inputs
    calib_rows = []
    for kind in ("random_train", "one_class", "noise", "dark"):
        m = static_quant(baseline, calibration_set(kind))
        calib_rows.append({"calibration": kind, "test_acc": evaluate(m, test_loader)})
        print(calib_rows[-1], flush=True)

    write_json("ptq.json", {"backend": BACKEND, "threads": torch.get_num_threads(), "torch": torch.__version__,
                            "rows": rows, "calibration_study": calib_rows})

    lines = [f"Quantized backend: `{BACKEND}` (x86 CPU). {torch.get_num_threads()} threads, torch {torch.__version__}. "
             f"Latency = median of 300 (batch 1) / 100 (batch 64) calls after warm-up.", "",
             "| variant | test acc | size, KB | latency b1, ms | latency b64, ms |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['test_acc']:.4f} | {r['size_bytes'] / 1024:.0f} | "
                     f"{r['latency_ms_b1']:.3f} | {r['latency_ms_b64']:.2f} |")
    lines += ["", "Static quantization of the baseline with different 500-image calibration sets:", "",
              "| calibration data | test acc |", "|---|---:|"]
    for r in calib_rows:
        lines.append(f"| {r['calibration']} | {r['test_acc']:.4f} |")
    (RESULTS / "ptq.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
