"""Task 4: knowledge distillation into a ~100k-parameter student.

Teacher = oversized baseline (frozen). Its logits for the 55k training images are computed once
and stored next to the images, so each student epoch costs the same with or without the teacher.
Both students start from the same initial weights and see the same batch order.
"""
import torch

from common import (Logger, evaluate, latency_ms, load_model, loaders, load_tensors, macs, n_params, save_model,
                    seed_everything, small_cnn, state_dict_bytes, train, write_json)

EPOCHS = 10
LR = 1e-3
T = 4.0
ALPHA = 0.5


@torch.no_grad()
def teacher_logits(teacher, x, batch=2000):
    teacher.eval()
    return torch.cat([teacher(x[i:i + batch]) for i in range(0, len(x), batch)])


def describe(model, test_loader):
    return {"test_acc": evaluate(model, test_loader), "params": n_params(model),
            "size_bytes": state_dict_bytes(model), "macs": macs(model)["dense"],
            "latency_ms_b1": latency_ms(model, 1), "latency_ms_b64": latency_ms(model, 64)}


def main():
    log = Logger("distill_log.txt")
    teacher = load_model("baseline")
    x_train, _ = load_tensors()["train"]
    soft = teacher_logits(teacher, x_train)
    _, val_loader, test_loader = loaders()
    results = {"teacher": describe(teacher, test_loader)}

    for name, kd in (("student_plain", None), ("student_distilled", {"T": T, "alpha": ALPHA})):
        seed_everything()
        student = small_cnn()                      # identical init for both students
        train_loader = loaders(extra_train=soft)[0]
        hist = train(student, train_loader, val_loader, EPOCHS, LR, kd=kd, log=log, tag=name)
        results[name] = {**describe(student, test_loader), "history": hist, "kd": kd}
        save_model(student, name)
        log(f"{name}: test acc {results[name]['test_acc']:.4f}, {results[name]['params']:,} params")
        write_json("distill.json", results)

    lines = ["| model | test acc | params | size, KB | MACs | latency b1, ms | latency b64, ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['test_acc']:.4f} | {r['params']:,} | {r['size_bytes'] / 1024:.0f} | "
                     f"{r['macs'] / 1e6:.2f}M | {r['latency_ms_b1']:.3f} | {r['latency_ms_b64']:.2f} |")
    from common import RESULTS
    (RESULTS / "distill.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


if __name__ == "__main__":
    main()
