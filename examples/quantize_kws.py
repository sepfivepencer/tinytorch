"""Post-training int8 quantization of the wake-word model, error analysis and export.

    python examples/quantize_kws.py

Needs models/kws_dscnn.npz and the feature cache from examples/train_kws.py.
Writes models/kws_dscnn.wkch, docs/results/quant.json, docs/img/quant_sqnr.png and
docs/img/quant_bits.png.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from tinytorch import Tensor, kws, no_grad, quant, wakechip

ROOT = Path(__file__).resolve().parents[1]


def acc(logits: np.ndarray, y: np.ndarray) -> float:
    return float((logits.argmax(1) == y).mean())


def main() -> None:
    model = kws.KWSModel.load(ROOT / "models" / "kws_dscnn.npz")
    cache = sorted((ROOT / "data").glob("kws_features_aug*_mfcc*.npz"))[0]
    z = np.load(cache)
    x_test, y_test = model.norm(z["x_test"][0]), z["y_test"]
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(z["x_train"].shape[1], 1000, replace=False)
    x_cal = model.norm(z["x_train"][0][calib_idx])  # calibration: 1000 clean train clips

    with no_grad():
        float_logits = np.concatenate(
            [model.net(Tensor(x_test[i : i + 1000])).data for i in range(0, len(x_test), 1000)]
        )
    layers = quant.fold(model.net)
    folded_logits = quant.float_forward(layers, x_test)[-1]
    res: dict = {
        "float32_acc": acc(float_logits, y_test),
        "folded_acc": acc(folded_logits, y_test),
        "n_test": int(len(y_test)),
    }
    print(f"float32 {res['float32_acc']:.2%}   BN folded {res['folded_acc']:.2%}")

    meta = {
        "mfcc": model.cfg.to_dict(),
        "norm_mean": model.norm.mean,
        "norm_std": model.norm.std,
        "input_shape": x_test.shape[1:],
        "labels": list(model.labels),
    }
    ranges = {m: quant.calibrate(layers, x_cal, m) for m in ("minmax", "percentile")}
    variants = {}
    for method in ("minmax", "percentile"):
        for per_channel in (True, False):
            qm = quant.quantize(layers, ranges[method], per_channel=per_channel, meta=meta)
            name = f"{'per-channel' if per_channel else 'per-tensor'} / {method}"
            variants[name] = acc(qm.logits(x_test), y_test)
            print(f"int8 {name:28s} {variants[name]:.2%}")
    res["int8_variants"] = variants
    best_method = max(("minmax", "percentile"), key=lambda m: variants[f"per-channel / {m}"])
    res["chosen"] = f"per-channel / {best_method}"

    bits = {}
    for b in (8, 7, 6, 5, 4, 3):
        qm = quant.quantize(layers, ranges[best_method], per_channel=True, w_bits=b, meta=meta)
        bits[b] = acc(qm.logits(x_test), y_test)
        print(f"weights int{b}, activations int8: {bits[b]:.2%}")
    res["weight_bits"] = bits

    # Per-layer error analysis of the chosen int8 model.
    qm = quant.quantize(layers, ranges[best_method], per_channel=True, meta=meta)
    fl = quant.float_forward(layers, x_test)
    ia = qm.run(qm.quantize_input(x_test))
    names, w_sqnr, w_sqnr_t, a_sqnr = [], [], [], []
    for i, (fl_layer, ql) in enumerate(zip(layers, qm.layers, strict=True)):
        kind = fl_layer.kind
        if kind == "conv":
            kind = "dw" if fl_layer.groups > 1 else "pw" if fl_layer.w.shape[-1] == 1 else "conv"
        names.append(f"{i}:{kind}")
        if ql.w_q is not None:
            shape = (-1, *([1] * (fl_layer.w.ndim - 1)))
            w_sqnr.append(quant.sqnr_db(fl_layer.w, ql.w_q * ql.w_scale.reshape(shape)))
            qt, st = quant.quantize_weights(fl_layer.w, per_channel=False)
            w_sqnr_t.append(quant.sqnr_db(fl_layer.w, qt * st.reshape(shape)))
        else:
            w_sqnr.append(None)
            w_sqnr_t.append(None)
        a_sqnr.append(quant.sqnr_db(fl[i + 1], ql.out_q.dequantize(ia[i + 1])))
    res["layers"] = {
        "names": names,
        "weight_sqnr_db_per_channel": w_sqnr,
        "weight_sqnr_db_per_tensor": w_sqnr_t,
        "activation_sqnr_db": a_sqnr,
    }
    res["input_sqnr_db"] = quant.sqnr_db(fl[0], qm.in_q.dequantize(ia[0]))
    res["int8_acc"] = acc(qm.layers[-1].out_q.dequantize(ia[-1]), y_test)
    res["agreement_with_float"] = float((ia[-1].argmax(1) == folded_logits.argmax(1)).mean())

    # Export and check the C runtime on the whole test set, bit for bit.
    path = ROOT / "models" / "kws_dscnn.wkch"
    size = wakechip.export(qm, path)
    blob = path.read_bytes()
    t = time.time()
    c_out = wakechip.run_c(blob, ia[0])
    c_sec = (time.time() - t) / len(ia[0])
    res["export"] = {
        "file": "models/kws_dscnn.wkch",
        "bytes": size,
        "float32_param_bytes": 4 * model.net.num_parameters(),
        "int8_weight_bytes": int(sum(q.w_q.size for q in qm.layers if q.w_q is not None)),
        "c_bit_exact": bool(np.array_equal(c_out, ia[-1])),
        "c_acc": acc(c_out.astype(np.float64), y_test),
        "c_ms_per_clip": 1000 * c_sec,
        "macs_per_clip": macs(layers, x_test.shape[1:]),
    }
    print(json.dumps(res["export"], indent=2))
    (ROOT / "docs" / "results" / "quant.json").write_text(json.dumps(res, indent=2))
    plot(res)


def macs(layers, shape) -> int:
    _, length = shape
    total = 0
    for lay in layers:
        if lay.kind == "conv":
            c_out, c_in_g, k = lay.w.shape
            length = (length + 2 * lay.padding - k) // lay.stride + 1
            total += c_out * c_in_g * k * length
        elif lay.kind == "linear":
            total += lay.w.size
    return int(total)


def plot(res: dict) -> None:
    import _style
    import matplotlib.pyplot as plt

    _style.apply()
    lay = res["layers"]
    names = lay["names"]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    wc = [v if v is not None else np.nan for v in lay["weight_sqnr_db_per_channel"]]
    wt = [v if v is not None else np.nan for v in lay["weight_sqnr_db_per_tensor"]]
    a1.bar(x - 0.2, wc, 0.38, color=_style.COLORS[0], label="per-channel")
    a1.bar(x + 0.2, wt, 0.38, color=_style.COLORS[1], label="per-tensor")
    a1.set_xticks(x, names, rotation=45, ha="right")
    a1.set(title="int8 weight SQNR by layer (dB, higher is better)", ylabel="dB")
    a1.set_ylim(0, 62)
    a1.legend(loc="upper center", ncol=2)
    a2.plot(x, lay["activation_sqnr_db"], marker="o", color=_style.COLORS[0])
    a2.set_xticks(x, names, rotation=45, ha="right")
    a2.set(title="activation SQNR through the int8 network (dB)", ylabel="dB")
    for a in (a1, a2):
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "quant_sqnr.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    wb = {int(k): v for k, v in res["weight_bits"].items()}  # JSON keys are strings
    b = sorted(wb)
    accs = [100 * wb[k] for k in b]
    ax.plot(b, accs, marker="o", color=_style.COLORS[0], label="int-N weights, int8 activations")
    ax.axhline(100 * res["float32_acc"], ls="--", color=_style.MUTED, lw=1.5)
    ax.text(b[0], 100 * res["float32_acc"] + 0.6, "float32", color=_style.MUTED, fontsize=9)
    ax.set(xlabel="weight bits", ylabel="test accuracy (%)", title="Accuracy vs weight precision")
    ax.set_xticks(b)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "quant_bits.png")


if __name__ == "__main__":
    main()
