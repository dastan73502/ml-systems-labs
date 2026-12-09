"""Task 1: oversized baseline CNN (~1M parameters) on Fashion-MNIST."""
import torch

from common import (Logger, big_cnn, evaluate, latency_ms, loaders, macs, n_params, save_model, seed_everything,
                    state_dict_bytes, train, write_json)

EPOCHS = 8
LR = 1e-3


def main():
    log = Logger("baseline_log.txt")
    seed_everything()
    model = big_cnn()
    train_loader, val_loader, test_loader = loaders()
    history = train(model, train_loader, val_loader, EPOCHS, LR, log=log, tag="baseline")
    result = {
        "test_acc": evaluate(model, test_loader),
        "params": n_params(model),
        "size_bytes": state_dict_bytes(model),
        "latency_ms_b1": latency_ms(model, 1),
        "latency_ms_b64": latency_ms(model, 64),
        "macs": macs(model)["dense"],
        "threads": torch.get_num_threads(),
        "history": history,
    }
    save_model(model, "baseline")
    write_json("baseline.json", result)
    per_layer = {n: p.numel() for n, p in model.named_parameters()}
    log(f"params per tensor: {per_layer}")
    log(f"baseline: test acc {result['test_acc']:.4f}, params {result['params']:,}, "
        f"size {result['size_bytes'] / 1e6:.2f} MB, latency b1 {result['latency_ms_b1']:.3f} ms, "
        f"b64 {result['latency_ms_b64']:.2f} ms, MACs {result['macs']:,}")


if __name__ == "__main__":
    main()
