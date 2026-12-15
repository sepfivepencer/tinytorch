"""Train the DS-CNN wake-word model on Speech Commands v0.02 with TinyTorch.

    python examples/train_kws.py --data data/speech_commands --epochs 30 [--torch]

1. Builds the 12-class splits (10 keywords + silence + unknown).
2. Computes MFCCs with TinyTorch's own FFT / mel / DCT: the clean train set plus
   `--aug` augmented copies (time shift + background noise), cached in data/.
3. Trains with Adam + cosine learning-rate decay, keeps the best validation epoch.
4. Optionally trains the same network in PyTorch from the same initial weights and the
   same mini-batches (--torch), as a reference.
Writes models/kws_dscnn.npz, docs/results/kws.json, docs/img/kws_curves.png and
docs/img/kws_confusion.png.

Download the data first (2.3 GB):
    mkdir -p data/speech_commands && curl -L \
      https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz \
      | tar xz -C data/speech_commands
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import tinytorch.nn as nn
import tinytorch.nn.functional as F
from tinytorch import Tensor, audio, kws, no_grad, optim
from tinytorch.data import batches

ROOT = Path(__file__).resolve().parents[1]


def prepare(data: Path, n_aug: int, cfg: audio.MFCCConfig, seed: int = 0):
    cache = ROOT / "data" / f"kws_features_aug{n_aug}_mfcc{cfg.n_mfcc}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    rng = np.random.default_rng(seed)
    clips = kws.list_clips(data)
    noise = kws.load_noise(data)
    out = {}
    for split in ("train", "val", "test"):
        t = time.time()
        items = kws.balance(clips[split], rng)
        x, y = kws.load_clips(data, items, noise, rng)
        feats = [kws.features(x, cfg)]
        if split == "train":
            feats += [kws.features(kws.augment(x, y, noise, rng), cfg) for _ in range(n_aug)]
        out[f"x_{split}"] = np.stack(feats)  # (copies, N, C, L)
        out[f"y_{split}"] = y
        if split == "test":
            out["wav_test"] = (x * 32767).astype(np.int16)  # kept for the streaming demo
        print(f"{split}: {len(y)} clips, features in {time.time() - t:.0f}s", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def torch_twin(net: nn.Module, arch: dict):
    import torch

    w, layers = arch["width"], []
    layers += [torch.nn.Conv1d(arch["n_mfcc"], w, 5, stride=2, padding=2, bias=False)]
    layers += [torch.nn.BatchNorm1d(w), torch.nn.ReLU()]
    for _ in range(arch["blocks"]):
        layers += [torch.nn.Conv1d(w, w, 3, padding=1, groups=w, bias=False)]
        layers += [torch.nn.BatchNorm1d(w), torch.nn.ReLU()]
        layers += [torch.nn.Conv1d(w, w, 1, bias=False), torch.nn.BatchNorm1d(w)]
        layers += [torch.nn.ReLU()]
    layers += [torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Dropout(0.1)]
    layers += [torch.nn.Linear(w, 12)]
    tm = torch.nn.Sequential(*layers)
    ours = net.state_dict()
    state = tm.state_dict()
    keys = [k for k in state if not k.endswith("num_batches_tracked")]
    for k_t, (k_o, v) in zip(keys, ours.items(), strict=True):
        assert state[k_t].shape == v.shape, (k_t, k_o)
        state[k_t] = torch.from_numpy(v.copy())
    tm.load_state_dict(state)
    return tm


def evaluate(predict, x, y, batch=1000):
    preds = np.concatenate([predict(x[i : i + batch]).argmax(1) for i in range(0, len(x), batch)])
    return float((preds == y).mean()), preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "speech_commands")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aug", type=int, default=3, help="augmented copies of the train set")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--torch", action="store_true", help="also train the PyTorch twin")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = audio.MFCCConfig()
    d = prepare(args.data, args.aug, cfg)
    norm = kws.Normalizer.fit(d["x_train"][0])
    x_train = norm(d["x_train"])
    x_val, y_val = norm(d["x_val"][0]), d["y_val"]
    x_test, y_test = norm(d["x_test"][0]), d["y_test"]
    y_train = d["y_train"]

    arch = {"n_mfcc": cfg.n_mfcc, "width": args.width, "blocks": args.blocks}
    nn.manual_seed(args.seed)
    net = kws.ds_cnn(**arch)
    print(net)
    print(f"parameters: {net.num_parameters():,}")
    opt = optim.Adam(net.parameters(), lr=args.lr)

    tm = topt = None
    if args.torch:
        import torch

        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        tm = torch_twin(net, arch)
        topt = torch.optim.Adam(tm.parameters(), lr=args.lr)

    def ours_predict(xb):
        net.eval()
        with no_grad():
            return net(Tensor(xb)).data

    def torch_predict(xb):
        import torch

        tm.eval()
        with torch.no_grad():
            return tm(torch.from_numpy(xb)).numpy()

    rng = np.random.default_rng(args.seed)
    hist = {k: [] for k in ("loss", "val", "torch_loss", "torch_val", "sec")}
    best, best_state = -1.0, None
    n_steps = args.epochs * math.ceil(len(y_train) / args.batch)
    step = 0
    for epoch in range(args.epochs):
        # Each clip uses a random copy (clean or one of the augmented ones) this epoch.
        copy = rng.integers(0, x_train.shape[0], size=len(y_train))
        xe = x_train[copy, np.arange(len(y_train))]
        net.train()
        if tm is not None:
            tm.train()
        t0, losses, tlosses = time.time(), [], []
        for xb, yb in batches(xe, y_train, args.batch, shuffle=True, rng=rng):
            lr = 0.5 * args.lr * (1 + math.cos(math.pi * step / n_steps))  # cosine decay
            step += 1
            opt.lr = lr
            opt.zero_grad()
            loss = F.cross_entropy(net(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if tm is not None:
                import torch

                for g in topt.param_groups:
                    g["lr"] = lr
                topt.zero_grad()
                tl = torch.nn.functional.cross_entropy(
                    tm(torch.from_numpy(xb)), torch.from_numpy(yb)
                )
                tl.backward()
                topt.step()
                tlosses.append(tl.item())
        sec = time.time() - t0
        val, _ = evaluate(ours_predict, x_val, y_val)
        hist["loss"].append(float(np.mean(losses)))
        hist["val"].append(val)
        hist["sec"].append(sec)
        msg = f"epoch {epoch + 1:2d}  loss {np.mean(losses):.4f}  val {val:.2%}  {sec:.0f}s"
        if tm is not None:
            tval, _ = evaluate(torch_predict, x_val, y_val)
            hist["torch_loss"].append(float(np.mean(tlosses)))
            hist["torch_val"].append(tval)
            msg += f"   | torch loss {np.mean(tlosses):.4f}  val {tval:.2%}"
        print(msg, flush=True)
        if val > best:
            best, best_state = val, net.state_dict()

    net.load_state_dict(best_state)
    test_acc, preds = evaluate(ours_predict, x_test, y_test)
    print(f"TinyTorch test accuracy (best val epoch): {test_acc:.2%}")
    result = {
        "params": net.num_parameters(),
        "epochs": args.epochs,
        "best_val": best,
        "test": test_acc,
        "sec_per_epoch": float(np.mean(hist["sec"])),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "history": hist,
    }
    if tm is not None:
        t_test, _ = evaluate(torch_predict, x_test, y_test)
        result["torch_test_last_epoch"] = t_test
        result["test_last_epoch"] = evaluate(ours_predict, x_test, y_test)[0]
        print(f"PyTorch test accuracy (last epoch): {t_test:.2%}")

    model = kws.KWSModel(net, norm, cfg, kws.LABELS, arch)
    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models" / "kws_dscnn.npz")
    conf = np.zeros((12, 12), dtype=np.int64)
    np.add.at(conf, (y_test, preds), 1)
    result["confusion"] = conf.tolist()
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / "kws.json").write_text(json.dumps(result, indent=2))
    plot(result, conf)


def plot(result, conf) -> None:
    import _style
    import matplotlib.pyplot as plt

    _style.apply()
    h = result["history"]
    ep = np.arange(1, len(h["loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    a1.plot(ep, h["loss"], color=_style.COLORS[0], label="TinyTorch")
    a2.plot(ep, np.array(h["val"]) * 100, color=_style.COLORS[0], label="TinyTorch")
    if h["torch_loss"]:
        a1.plot(ep, h["torch_loss"], "--", color=_style.COLORS[1], label="PyTorch")
        a2.plot(ep, np.array(h["torch_val"]) * 100, "--", color=_style.COLORS[1], label="PyTorch")
        a1.legend()
    a1.set(title="train loss", xlabel="epoch")
    a2.set(title="validation accuracy (%)", xlabel="epoch")
    fig.suptitle(f"DS-CNN on Speech Commands, {result['params']:,} params", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "kws_curves.png")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    rate = conf / conf.sum(axis=1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    names = [n.strip("_") for n in kws.LABELS]
    ax.set_xticks(range(12), names, rotation=45, ha="right")
    ax.set_yticks(range(12), names)
    for i in range(12):
        for j in range(12):
            if conf[i, j]:
                ax.text(
                    j,
                    i,
                    conf[i, j],
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if rate[i, j] > 0.5 else _style.TEXT,
                )
    ax.set(
        xlabel="predicted",
        ylabel="true",
        title=f"Test confusion matrix (accuracy {result['test']:.1%})",
    )
    fig.savefig(ROOT / "docs" / "img" / "kws_confusion.png")


if __name__ == "__main__":
    main()
