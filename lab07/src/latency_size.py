"""Task 3: latency and on-disk size of dense vs sparse formats."""
import gzip
import io

import torch
import torch.nn.functional as F
from torch import nn

from common import (RESULTS, latency_ms, load_model, macs, n_nonzero, n_params, read_json, state_dict_bytes,
                    write_json)


def sparse_state_bytes(model, index_dtype=torch.int64):
    """Save every 2-D/4-D weight as CSR (values + column indices + row pointers), biases dense."""
    sd = {}
    for name, t in model.state_dict().items():
        if t.dim() >= 2:
            csr = t.flatten(1).to_sparse_csr()
            sd[name] = {"values": csr.values().clone(),
                        "col": csr.col_indices().to(index_dtype).clone(),
                        "crow": csr.crow_indices().to(index_dtype).clone(),
                        "shape": tuple(t.shape)}
        else:
            sd[name] = t
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getbuffer().nbytes


def gzip_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=9))


class SparseFC1(nn.Module):
    """Same network, but fc1 (98% of the weights) runs as CSR sparse x dense matmul."""

    def __init__(self, model):
        super().__init__()
        self.m = model
        self.w1 = model.fc1.weight.detach().to_sparse_csr()

    def forward(self, x):
        m = self.m
        x = F.max_pool2d(F.relu(m.conv1(x)), 2)
        x = F.max_pool2d(F.relu(m.conv2(x)), 2).flatten(1)
        x = F.relu((self.w1 @ x.T).T + m.fc1.bias)
        return m.fc2(x)


def main():
    names = ["baseline", "pruned_global_90", "pruned_global_95", "structured_10", "structured_25", "structured_50"]
    rows = []
    base_acc = read_json("baseline.json")["test_acc"]
    prune = read_json("prune.json")
    acc = {"baseline": base_acc}
    for r in prune["unstructured"]:
        if r["scope"] == "global" and r["target_sparsity"] in (0.9, 0.95):
            acc[f"pruned_global_{int(r['target_sparsity'] * 100)}"] = r["acc_after_ft"]
    for r in prune["structured"]:
        acc[f"structured_{int(r['filter_ratio'] * 100)}"] = r["acc_after_ft"]

    for name in names:
        m = load_model(name)
        mc = macs(m)
        row = {"model": name, "acc": acc[name], "params": n_params(m), "nonzero": n_nonzero(m),
               "dense_macs": mc["dense"], "nonzero_macs": mc["nonzero"],
               "dense_bytes": state_dict_bytes(m), "gzip_bytes": gzip_bytes(m),
               "csr64_bytes": sparse_state_bytes(m, torch.int64), "csr32_bytes": sparse_state_bytes(m, torch.int32),
               "lat_dense_b1": latency_ms(m, 1), "lat_dense_b64": latency_ms(m, 64)}
        if name.startswith("pruned") or name == "baseline":
            s = SparseFC1(m).eval()
            with torch.no_grad():
                x = torch.randn(8, 1, 28, 28)
                assert torch.allclose(s(x), m(x), atol=1e-4)
            row["lat_sparse_b1"] = latency_ms(s, 1)
            row["lat_sparse_b64"] = latency_ms(s, 64)
        rows.append(row)
        print(row, flush=True)
    write_json("latency_size.json", rows)

    mb = lambda b: f"{b / 1e6:.2f}"
    lines = ["| model | test acc | non-zero params | dense MACs | non-zero MACs | latency b1 dense, ms | "
             "latency b1 CSR fc1, ms | latency b64 dense, ms | latency b64 CSR fc1, ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['acc']:.4f} | {r['nonzero']:,} | {r['dense_macs'] / 1e6:.2f}M | "
                     f"{r['nonzero_macs'] / 1e6:.2f}M | {r['lat_dense_b1']:.3f} | "
                     f"{r.get('lat_sparse_b1', float('nan')):.3f} | {r['lat_dense_b64']:.2f} | "
                     f"{r.get('lat_sparse_b64', float('nan')):.2f} |")
    lines += ["", "| model | dense .pt, MB | dense .pt gzip, MB | CSR int64 idx, MB | CSR int32 idx, MB |",
              "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {mb(r['dense_bytes'])} | {mb(r['gzip_bytes'])} | {mb(r['csr64_bytes'])} | "
                     f"{mb(r['csr32_bytes'])} |")
    (RESULTS / "latency_size.md").write_text("\n".join(lines).replace("nan", "–") + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
