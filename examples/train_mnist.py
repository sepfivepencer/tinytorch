"""Train the same MNIST models in TinyTorch and PyTorch and compare.

Both frameworks start from identical weights and see identical mini-batches, so any gap
in accuracy comes from the frameworks themselves, not from luck.

    python examples/train_mnist.py --epochs 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tinytorch.nn as nn
import tinytorch.nn.functional as F
from tinytorch import Tensor, no_grad, optim
from tinytorch.data import batches, load_mnist

ROOT = Path(__file__).resolve().parents[1]


def build(kind: str) -> nn.Module:
    if kind == "mlp":  # 784 -> 128 -> 10, ~101k params
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    if kind == "cnn":  # rows as channels: (N, 28, 28) is (N, C=28, L=28), ~36k params
        return nn.Sequential(
            nn.Conv1d(28, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1, groups=64),  # depthwise
            nn.Conv1d(64, 64, 1),  # pointwise
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 14, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
    raise ValueError(kind)


def torch_twin(model: nn.Module, kind: str):
    import torch

    tm = torch.nn.Sequential(
        *(
            [
                torch.nn.Flatten(),
                torch.nn.Linear(784, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 10),
            ]
            if kind == "mlp"
            else [
                torch.nn.Conv1d(28, 64, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv1d(64, 64, 3, stride=2, padding=1, groups=64),
                torch.nn.Conv1d(64, 64, 1),
                torch.nn.ReLU(),
                torch.nn.Flatten(),
                torch.nn.Linear(64 * 14, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 10),
            ]
        )
    )
    tm.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in model.state_dict().items()})
    return tm


def accuracy_tt(model, x, y) -> float:
    model.eval()
    with no_grad():
        correct = sum(
            int((model(Tensor(xb)).data.argmax(1) == yb).sum()) for xb, yb in batches(x, y, 1000)
        )
    model.train()
    return correct / len(x)


def run(kind: str, epochs: int, lr: float, bs: int, seed: int, data):
    import torch

    x_tr, y_tr, x_te, y_te = data
    nn.manual_seed(seed)
    model = build(kind)
    tmodel = torch_twin(model, kind)
    opt = optim.Adam(model.parameters(), lr=lr)
    topt = torch.optim.Adam(tmodel.parameters(), lr=lr)
    torch.set_num_threads(1)  # fair-ish: our NumPy code is mostly single-threaded too

    hist = {
        "tinytorch": {"loss": [], "test_acc": [], "sec": []},
        "pytorch": {"loss": [], "test_acc": [], "sec": []},
    }
    for epoch in range(epochs):
        order = list(batches(x_tr, y_tr, bs, shuffle=True, rng=np.random.default_rng(seed + epoch)))
        for name in ("tinytorch", "pytorch"):
            t0, losses = time.perf_counter(), []
            for xb, yb in order:
                if name == "tinytorch":
                    opt.zero_grad()
                    loss = F.cross_entropy(model(Tensor(xb)), yb)
                    loss.backward()
                    opt.step()
                else:
                    topt.zero_grad()
                    loss = torch.nn.functional.cross_entropy(
                        tmodel(torch.from_numpy(xb)), torch.from_numpy(yb)
                    )
                    loss.backward()
                    topt.step()
                losses.append(loss.item())
            hist[name]["sec"].append(time.perf_counter() - t0)
            hist[name]["loss"].append(losses)
        with torch.no_grad():
            tacc = (tmodel(torch.from_numpy(x_te)).argmax(1).numpy() == y_te).mean()
        hist["tinytorch"]["test_acc"].append(accuracy_tt(model, x_te, y_te))
        hist["pytorch"]["test_acc"].append(float(tacc))
        ours, ref = hist["tinytorch"], hist["pytorch"]
        print(
            f"[{kind}] epoch {epoch + 1}: test acc tinytorch {ours['test_acc'][-1]:.4f}"
            f" | pytorch {ref['test_acc'][-1]:.4f}"
            f" | sec {ours['sec'][-1]:.1f} vs {ref['sec'][-1]:.1f}"
        )
    return {"params": model.num_parameters(), **hist}


def plot(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(results)
    fig, axes = plt.subplots(len(kinds), 2, figsize=(10, 3.6 * len(kinds)), squeeze=False)
    colors = {"tinytorch": "#2a6fdb", "pytorch": "#e8710a"}
    for row, kind in enumerate(kinds):
        r = results[kind]
        ax_loss, ax_acc = axes[row]
        for name in ("tinytorch", "pytorch"):
            per_step = np.concatenate(r[name]["loss"])
            k = 50  # moving average to make the curve readable
            smooth = np.convolve(per_step, np.ones(k) / k, mode="valid")
            steps_per_epoch = len(r[name]["loss"][0])
            ax_loss.plot(
                np.arange(len(smooth)) / steps_per_epoch,
                smooth,
                label=name,
                color=colors[name],
                lw=1.4,
                ls="-" if name == "tinytorch" else "--",
            )
            epochs = np.arange(1, len(r[name]["test_acc"]) + 1)
            ax_acc.plot(
                epochs,
                np.array(r[name]["test_acc"]) * 100,
                marker="o",
                label=name,
                color=colors[name],
                ls="-" if name == "tinytorch" else "--",
            )
        ax_loss.set(
            title=f"{kind.upper()} ({r['params']:,} params): training loss",
            xlabel="epoch",
            ylabel="cross-entropy (50-step avg)",
            yscale="log",
        )
        ax_acc.set(title=f"{kind.upper()}: test accuracy", xlabel="epoch", ylabel="accuracy (%)")
        for ax in (ax_loss, ax_acc):
            ax.grid(alpha=0.3)
            ax.legend(frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,cnn")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_mnist(ROOT / "data" / "mnist")
    results = {
        k: run(k, args.epochs, args.lr, args.batch_size, args.seed, data)
        for k in args.models.split(",")
    }
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    summary = {
        k: {
            "params": r["params"],
            "tinytorch_test_acc": r["tinytorch"]["test_acc"][-1],
            "pytorch_test_acc": r["pytorch"]["test_acc"][-1],
            "tinytorch_sec_per_epoch": float(np.mean(r["tinytorch"]["sec"])),
            "pytorch_sec_per_epoch": float(np.mean(r["pytorch"]["sec"])),
        }
        for k, r in results.items()
    }
    (ROOT / "docs" / "results" / "mnist.json").write_text(json.dumps(summary, indent=2))
    plot(results, ROOT / "docs" / "img" / "mnist_curves.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
