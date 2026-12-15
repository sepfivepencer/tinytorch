"""Post-training int8 quantization with integer-only inference (stage 5).

Pipeline for a trained `Sequential` of Conv1d / BatchNorm1d / ReLU / GlobalAvgPool1d /
Dropout / Linear (the DS-CNN):

1. `fold(net)`        fold each BatchNorm into the conv before it -> plain float layers.
2. `calibrate(...)`   run float inference on a few hundred clips, record each activation's
                      range (min/max or percentiles).
3. `quantize(...)`    weights -> int8 (symmetric, per output channel), biases -> int32,
                      activations -> int8 with a scale and zero point, and every rescale
                      factor -> a fixed-point (int32 multiplier, shift) pair.
4. `QModel.run(...)`  integer-only inference, exactly what WakeChip computes: int8 x int8
                      products, int32 accumulators, fixed-point requantization.

The affine mapping is  real = scale * (q - zero_point).  A conv output channel c is

    acc[c] = bias_q[c] + sum (x_q - zp_x) * w_q[c]                         (int32)
    y_q[c] = clamp(zp_y + round(acc[c] * M[c]), lo, 127),  M[c] = s_x s_w[c] / s_y

and M[c] is applied as (acc * m0[c]) >> shift[c] with rounding, m0 a 31-bit integer.
ReLU is free: clamping at lo = zp_y is exactly max(0, y) in the real domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import nn
from .nn.functional import im2col1d

INT8_MIN, INT8_MAX = -128, 127


# ---------------------------------------------------------------- float graph
@dataclass
class FloatLayer:
    """A conv/linear layer with BatchNorm already folded in, or a global average pool."""

    kind: str  # "conv", "linear" or "avgpool"
    w: np.ndarray | None = None  # conv: (C_out, C_in/groups, K), linear: (C_out, C_in)
    b: np.ndarray | None = None
    stride: int = 1
    padding: int = 0
    groups: int = 1
    relu: bool = False


def fold(net: nn.Sequential) -> list[FloatLayer]:
    """Turn a trained Sequential into float layers with BatchNorm folded into the conv.

    In eval mode BN is y = gamma (x - mu) / sqrt(var + eps) + beta: a per-channel affine
    map. Applied after a conv it can be merged into the conv's weights and bias:
        w' = w * gamma / std,   b' = (b - mu) * gamma / std + beta.
    """
    layers: list[FloatLayer] = []
    for i in range(len(net)):
        m = net[i]
        if isinstance(m, nn.Conv1d):
            b = m.bias.data.astype(np.float64) if m.bias is not None else None
            w = m.weight.data.astype(np.float64)
            layers.append(FloatLayer("conv", w, b, m.stride, m.padding, m.groups))
        elif isinstance(m, nn.Linear):
            b = m.bias.data.astype(np.float64) if m.bias is not None else None
            layers.append(FloatLayer("linear", m.weight.data.astype(np.float64), b))
        elif isinstance(m, nn.BatchNorm1d):
            prev = layers[-1]
            if prev.kind not in ("conv", "linear") or prev.relu:
                raise ValueError("BatchNorm must directly follow a conv or linear layer")
            scale = m.weight.data / np.sqrt(m.running_var.data.astype(np.float64) + m.eps)
            b = prev.b if prev.b is not None else np.zeros(prev.w.shape[0])
            prev.w = prev.w * scale.reshape(-1, *([1] * (prev.w.ndim - 1)))
            prev.b = (b - m.running_mean.data) * scale + m.bias.data
        elif isinstance(m, nn.ReLU):
            layers[-1].relu = True
        elif isinstance(m, nn.GlobalAvgPool1d):
            layers.append(FloatLayer("avgpool"))
        elif isinstance(m, nn.Dropout | nn.Flatten):
            continue  # identity at inference
        else:
            raise TypeError(f"cannot quantize layer {m!r}")
    for layer in layers:
        if layer.kind != "avgpool" and layer.b is None:
            layer.b = np.zeros(layer.w.shape[0])
    return layers


def _conv(x: np.ndarray, w: np.ndarray, stride: int, padding: int, groups: int, pad_value=0):
    """Plain NumPy conv1d (no autograd), any dtype. x (N, C, L), w (C_out, C_in/g, K)."""
    n, c_in, _ = x.shape
    c_out, c_in_g, k = w.shape
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding)), constant_values=pad_value)
    cols = im2col1d(x, k, stride)  # N, L_out, C_in, K
    l_out = cols.shape[1]
    if groups == c_in == c_out:  # depthwise
        return np.einsum("nlck,ck->ncl", cols, w[:, 0, :])
    g, c_out_g = groups, c_out // groups
    cols = cols.reshape(n, l_out, g, c_in_g * k)
    w2 = w.reshape(g, c_out_g, c_in_g * k)
    out = np.einsum("nlgi,goi->ngol", cols, w2)
    return out.reshape(n, c_out, l_out)


def float_forward(layers: list[FloatLayer], x: np.ndarray) -> list[np.ndarray]:
    """Run the folded float model; returns [input, output of layer 0, layer 1, ...]."""
    acts = [x.astype(np.float64)]
    for layer in layers:
        a = acts[-1]
        if layer.kind == "conv":
            a = _conv(a, layer.w, layer.stride, layer.padding, layer.groups)
            a = a + layer.b[None, :, None]
        elif layer.kind == "linear":
            a = a @ layer.w.T + layer.b
        else:
            a = a.mean(axis=-1)
        if layer.relu:
            a = np.maximum(a, 0.0)
        acts.append(a)
    return acts


# ---------------------------------------------------------------- quantization maths
@dataclass(frozen=True)
class QParams:
    scale: float
    zero_point: int

    def quantize(self, x: np.ndarray) -> np.ndarray:
        q = np.round(np.asarray(x) / self.scale) + self.zero_point
        return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        return self.scale * (q.astype(np.float64) - self.zero_point)


def choose_qparams(lo: float, hi: float) -> QParams:
    """Asymmetric int8 params covering [lo, hi]. The range always contains 0, so real 0 is
    exactly representable (needed for zero padding and ReLU)."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    if hi - lo < 1e-12:
        hi = lo + 1e-6
    # Rounded to float32 because that is how the scale is stored in the exported file.
    scale = float(np.float32((hi - lo) / (INT8_MAX - INT8_MIN)))
    zp = int(np.clip(round(INT8_MIN - lo / scale), INT8_MIN, INT8_MAX))
    return QParams(scale, zp)


def quantize_weights(w: np.ndarray, per_channel: bool = True, bits: int = 8):
    """Symmetric weight quantization -> (int8 weights, float scale per output channel).

    Symmetric (zero point 0) keeps the integer inner loop a plain multiply-add. Per-channel
    scales matter for folded BN, where channels can differ in range by 100x.
    """
    qmax = 2 ** (bits - 1) - 1
    flat = np.abs(w.reshape(w.shape[0], -1))
    amax = flat.max(axis=1) if per_channel else np.full(w.shape[0], flat.max())
    scale = np.maximum(amax, 1e-12) / qmax
    q = np.round(w / scale.reshape(-1, *([1] * (w.ndim - 1))))
    return np.clip(q, -qmax, qmax).astype(np.int8), scale


def quantize_multiplier(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real multipliers m > 0 -> (m0 int32 in [2^30, 2^31), shift) with
    m ~= m0 * 2^-shift. shift is the total right shift applied to acc * m0."""
    m = np.asarray(m, dtype=np.float64)
    frac, exp = np.frexp(m)  # m = frac * 2^exp, frac in [0.5, 1)
    m0 = np.round(frac * (1 << 31)).astype(np.int64)
    carry = m0 == (1 << 31)
    m0[carry] //= 2
    exp = exp + carry
    shift = 31 - exp
    if (shift < 1).any() or (shift > 62).any():
        raise ValueError("requantization multiplier out of range")
    return m0.astype(np.int32), shift.astype(np.int32)


def requantize(acc: np.ndarray, m0: np.ndarray, shift: np.ndarray, zp: int, lo: int):
    """int32 accumulators -> int8: zp + round(acc * m0 / 2^shift), clamped to [lo, 127].

    Rounding is round-half-up via adding 2^(shift-1) before an arithmetic right shift; the
    C runtime does exactly the same in int64, so results are bit-identical.
    """
    prod = acc.astype(np.int64) * m0.astype(np.int64)
    rnd = np.left_shift(np.int64(1), (shift - 1).astype(np.int64))
    y = np.right_shift(prod + rnd, shift.astype(np.int64)) + zp
    return np.clip(y, lo, INT8_MAX).astype(np.int8)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 log10(|x|^2 / |x - x_hat|^2).
    Each extra bit is worth ~6 dB; int8 on a well-scaled tensor gives ~40 dB."""
    noise = np.sum((ref - approx) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(np.sum(ref**2) / noise))


# ---------------------------------------------------------------- quantized model
@dataclass
class QLayer:
    kind: str
    in_q: QParams
    out_q: QParams
    relu: bool = False
    w_q: np.ndarray | None = None  # int8
    w_scale: np.ndarray | None = None  # float per output channel (for analysis only)
    bias_q: np.ndarray | None = None  # int32
    m0: np.ndarray | None = None  # int32 per output channel
    shift: np.ndarray | None = None  # int32 per output channel
    stride: int = 1
    padding: int = 0
    groups: int = 1


@dataclass
class QModel:
    in_q: QParams
    layers: list[QLayer]
    meta: dict = field(default_factory=dict)

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        return self.in_q.quantize(x)

    def run(self, x_q: np.ndarray) -> list[np.ndarray]:
        """Integer-only inference. x_q: int8 (N, C, L). Returns int8 activations per layer."""
        acts = [x_q]
        for layer in self.layers:
            acts.append(_run_layer(layer, acts[-1]))
        return acts

    def logits(self, x: np.ndarray) -> np.ndarray:
        """float features (already normalised) -> dequantized float logits."""
        out = self.run(self.quantize_input(x))[-1]
        return self.layers[-1].out_q.dequantize(out)

    def size_bytes(self) -> int:
        return sum(lay.w_q.size + 4 * lay.bias_q.size for lay in self.layers if lay.w_q is not None)


ACC_MIN, ACC_MAX = -(2**31), 2**31 - 1


def _run_layer(layer: QLayer, x: np.ndarray) -> np.ndarray:
    zp_in = layer.in_q.zero_point
    lo = layer.out_q.zero_point if layer.relu else INT8_MIN
    if layer.kind == "avgpool":
        # Same scale in and out: y = zp + round(sum(x - zp) / L), integer division rounding
        # half up (floor((2 s + L) / 2L)), identical in C.
        s = (x.astype(np.int64) - zp_in).sum(axis=-1)
        length = x.shape[-1]
        y = np.floor_divide(2 * s + length, 2 * length) + layer.out_q.zero_point
        return np.clip(y, lo, INT8_MAX).astype(np.int8)
    xc = x.astype(np.int64) - zp_in  # (x - zp_x), exact in int
    if layer.kind == "conv":
        # Padding in the real domain is 0, which is zp_x in the int domain, i.e. 0 after
        # subtracting zp_x: so pad xc with zeros.
        acc = _conv(xc, layer.w_q.astype(np.int64), layer.stride, layer.padding, layer.groups)
        acc = acc + layer.bias_q.astype(np.int64)[None, :, None]
        m0, shift = layer.m0[None, :, None], layer.shift[None, :, None]
    else:
        acc = xc @ layer.w_q.astype(np.int64).T + layer.bias_q
        m0, shift = layer.m0[None, :], layer.shift[None, :]
    if acc.min(initial=0) < ACC_MIN or acc.max(initial=0) > ACC_MAX:
        raise OverflowError("int32 accumulator overflow")
    return requantize(acc, m0, shift, layer.out_q.zero_point, lo)


def calibrate(
    layers: list[FloatLayer], x: np.ndarray, method: str = "minmax", pct: float = 99.99
) -> list[tuple[float, float]]:
    """Activation ranges [input, layer 0 out, ...] observed on calibration data.

    "minmax" uses the extremes; "percentile" clips the rare outliers (pct / 100-pct), which
    spends the 256 levels on the values that actually occur at the cost of saturating a
    few.
    """
    acts = float_forward(layers, x)
    if method == "minmax":
        return [(float(a.min()), float(a.max())) for a in acts]
    if method == "percentile":
        return [(float(np.percentile(a, 100 - pct)), float(np.percentile(a, pct))) for a in acts]
    raise ValueError(method)


def quantize(
    layers: list[FloatLayer],
    ranges: list[tuple[float, float]],
    per_channel: bool = True,
    w_bits: int = 8,
    meta: dict | None = None,
) -> QModel:
    qps = [choose_qparams(lo, hi) for lo, hi in ranges]
    qlayers = []
    for i, layer in enumerate(layers):
        in_q, out_q = qps[i], qps[i + 1]
        if layer.kind == "avgpool":
            # Averaging never leaves the input range: reuse the input params, so the
            # integer pool needs no multiplier at all.
            qps[i + 1] = out_q = in_q
            qlayers.append(QLayer("avgpool", in_q, out_q, layer.relu))
            continue
        w_q, w_s = quantize_weights(layer.w, per_channel, w_bits)
        bias_q = np.round(layer.b / (in_q.scale * w_s)).astype(np.int64)
        if np.abs(bias_q).max(initial=0) > ACC_MAX:
            raise OverflowError("bias does not fit int32")
        m0, shift = quantize_multiplier(in_q.scale * w_s / out_q.scale)
        qlayers.append(
            QLayer(
                layer.kind,
                in_q,
                out_q,
                layer.relu,
                w_q,
                w_s,
                bias_q.astype(np.int32),
                m0,
                shift,
                layer.stride,
                layer.padding,
                layer.groups,
            )
        )
    return QModel(qps[0], qlayers, meta or {})
