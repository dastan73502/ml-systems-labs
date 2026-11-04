import json
import random
from pathlib import Path

import torch
from sklearn.datasets import make_moons

from engine import Value
from nn import MLP, bce_with_logits

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPS = 1e-6


def expr(a, b, c, lib):
    if lib == "engine":
        d = a * b + c ** 3
        e = (d / (a + 2.0)).tanh()
        f = (e * c).exp() + (b * b + 1.0).log() - a.relu() * c.sigmoid()
        return f + d * a
    d = a * b + c ** 3
    e = torch.tanh(d / (a + 2.0))
    f = torch.exp(e * c) + torch.log(b * b + 1.0) - torch.relu(a) * torch.sigmoid(c)
    return f + d * a


def numeric(fn, xs, i):
    up = list(xs)
    dn = list(xs)
    up[i] += EPS
    dn[i] -= EPS
    return (fn(up) - fn(dn)) / (2 * EPS)


def check_expression():
    xs = [1.5, -0.8, 0.6]
    vs = [Value(x) for x in xs]
    out = expr(*vs, "engine")
    out.backward()
    ts = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
    tout = expr(*ts, "torch")
    tout.backward()
    fn = lambda z: expr(*[Value(v) for v in z], "engine").data
    rows = []
    for name, v, t, i in zip("abc", vs, ts, range(3)):
        num = numeric(fn, xs, i)
        rows.append({"param": name, "engine": v.grad, "torch": t.grad.item(), "numeric": num,
                     "abs_err_torch": abs(v.grad - t.grad.item()), "abs_err_numeric": abs(v.grad - num)})
    return {"value_engine": out.data, "value_torch": tout.item(), "rows": rows}


def check_accumulation():
    a = Value(3.0)
    y = a * a + a * 2.0 + a
    y.backward()
    ta = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    ty = ta * ta + ta * 2.0 + ta
    ty.backward()
    reuse = {"engine": a.grad, "torch": ta.grad.item(), "expected": 2 * 3.0 + 2.0 + 1.0}
    b = Value(2.0)
    (b * b).backward()
    first = b.grad
    (b * b).backward()
    tb = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    (tb * tb).backward()
    (tb * tb).backward()
    twice = {"engine_after_1": first, "engine_after_2": b.grad, "torch_after_2": tb.grad.item()}
    return {"reused_node": reuse, "two_backward_calls": twice}


def torch_mlp_from(model):
    layers = []
    for layer in model.layers:
        w = torch.tensor([[p.data for p in n.w] for n in layer.neurons], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([n.b.data for n in layer.neurons], dtype=torch.float64, requires_grad=True)
        layers.append((w, b, layer.neurons[0].act))
    return layers


def torch_forward(layers, X):
    h = X
    for w, b, act in layers:
        h = h @ w.T + b
        if act:
            h = torch.tanh(h)
    return h.squeeze(-1)


def check_mlp():
    random.seed(0)
    X, y = make_moons(n_samples=16, noise=0.1, random_state=0)
    model = MLP(2, [8, 8, 1])
    loss = sum(bce_with_logits(model([Value(v) for v in x]), float(t)) for x, t in zip(X, y)) / len(X)
    model.zero_grad()
    loss.backward()
    layers = torch_mlp_from(model)
    tX = torch.tensor(X, dtype=torch.float64)
    ty = torch.tensor(y, dtype=torch.float64)
    tloss = torch.nn.functional.binary_cross_entropy_with_logits(torch_forward(layers, tX), ty)
    tloss.backward()
    eng = [p.grad for p in model.parameters()]
    tg = []
    for w, b, _ in layers:
        for r in range(w.shape[0]):
            tg += w.grad[r].tolist() + [b.grad[r].item()]
    params = model.parameters()

    def loss_at(i, delta):
        old = params[i].data
        params[i].data = old + delta
        val = sum(bce_with_logits(model([Value(v) for v in x]), float(t)) for x, t in zip(X, y)).data / len(X)
        params[i].data = old
        return val

    num = [(loss_at(i, EPS) - loss_at(i, -EPS)) / (2 * EPS) for i in range(len(params))]
    rel = lambda a, b: abs(a - b) / max(1e-12, abs(a) + abs(b))
    return {
        "params": len(params),
        "loss_engine": loss.data,
        "loss_torch": tloss.item(),
        "max_abs_err_torch": max(abs(a - b) for a, b in zip(eng, tg)),
        "max_abs_err_numeric": max(abs(a - b) for a, b in zip(eng, num)),
        "max_rel_err_numeric": max(rel(a, b) for a, b in zip(eng, num)),
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    res = {"expression": check_expression(), "accumulation": check_accumulation(), "mlp": check_mlp()}
    (RESULTS / "gradcheck.json").write_text(json.dumps(res, indent=2))
    e, acc, m = res["expression"], res["accumulation"], res["mlp"]
    lines = [
        "# Gradient check: engine vs PyTorch autograd vs central differences",
        "",
        f"Central differences with eps = {EPS}, PyTorch in float64.",
        "",
        "## Expression with + * ** / tanh exp log relu sigmoid",
        "",
        f"Forward value: engine {e['value_engine']:.12f}, torch {e['value_torch']:.12f}",
        "",
        "| param | engine | torch | numeric | abs err vs torch | abs err vs numeric |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in e["rows"]:
        lines.append(f"| {r['param']} | {r['engine']:.10f} | {r['torch']:.10f} | {r['numeric']:.10f} | {r['abs_err_torch']:.2e} | {r['abs_err_numeric']:.2e} |")
    ru, tw = acc["reused_node"], acc["two_backward_calls"]
    lines += [
        "",
        "## Gradient accumulation",
        "",
        f"- Node used three times, y = a*a + 2a + a at a = 3: engine {ru['engine']}, torch {ru['torch']}, expected {ru['expected']}.",
        f"- Two backward calls on b*b at b = 2 without zeroing: engine {tw['engine_after_1']} then {tw['engine_after_2']}, torch {tw['torch_after_2']}. Gradients add up, so `zero_grad` is required before each step.",
        "",
        "## MLP 2-8-8-1, BCE with logits, 16 make_moons points",
        "",
        f"- Parameters: {m['params']}",
        f"- Loss: engine {m['loss_engine']:.12f}, torch {m['loss_torch']:.12f}",
        f"- Max abs error vs torch over all parameters: {m['max_abs_err_torch']:.2e}",
        f"- Max abs error vs numeric: {m['max_abs_err_numeric']:.2e}, max relative error: {m['max_rel_err_numeric']:.2e}",
    ]
    (RESULTS / "gradcheck.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
