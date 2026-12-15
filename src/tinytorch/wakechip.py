"""WakeChip binary model format (.wkch), version 1. Writer, reader and C reference runner.

Everything is little-endian. The file is a header, a front-end section, one record per
layer and a CRC-32 of all preceding bytes. Every array starts on a 4-byte boundary.

    Header (32 bytes)
      char[4]  magic "WKCH"
      u16      version (1)
      u16      n_layers
      u16      in_channels  (MFCC coefficients, 20)
      u16      in_length    (frames, 49)
      u16      n_classes
      u16      reserved (0)
      f32      input scale          real = scale * (q - zero_point)
      i32      input zero point
      u32      total file size in bytes (including the CRC)
      u32      reserved (0)

    Front end (how the chip's DSP must make the input)
      u32      sample_rate, n_fft, hop, n_mels, n_mfcc
      f32      fmin, fmax, log_eps
      f32[in_channels]  normalisation mean
      f32[in_channels]  normalisation std      x = (mfcc - mean) / std, then quantize

    Layer record (repeated n_layers times)
      u8       type: 1 = conv1d, 2 = global average pool, 3 = linear
      u8       flags: bit 0 = fused ReLU
      u16      reserved (0)
      u16      c_in, c_out, kernel, stride, padding, groups
      u32      reserved (0)
      i32      input zero point, output zero point
      f32      input scale, output scale   (for debugging; the integer path ignores them)
      -- types 1 and 3 only --
      i8[c_out * c_in/groups * kernel]  weights, row-major (c_out, c_in/groups, kernel),
                                        zero-padded to a multiple of 4 bytes
      i32[c_out]  bias              (scale = input scale * weight scale)
      i32[c_out]  multiplier m0     y = zp_out + ((acc * m0 + 2^(shift-1)) >> shift)
      i32[c_out]  shift

    Footer
      u32      CRC-32 (zlib / IEEE 802.3) of every byte before it
"""

from __future__ import annotations

import ctypes
import struct
import zlib
from pathlib import Path

import numpy as np

from .quant import QLayer, QModel, QParams

MAGIC = b"WKCH"
VERSION = 1
TYPE_CODES = {"conv": 1, "avgpool": 2, "linear": 3}
TYPE_NAMES = {v: k for k, v in TYPE_CODES.items()}
_HEADER = struct.Struct("<4sHHHHHHfiII")
_FRONT = struct.Struct("<IIIIIfff")
_LAYER = struct.Struct("<BBHHHHHHHIiiff")  # 36 bytes


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def _layer_dims(layer: QLayer) -> tuple[int, int, int]:
    if layer.kind == "conv":
        c_out, c_in_g, k = layer.w_q.shape
        return c_in_g * layer.groups, c_out, k
    if layer.kind == "linear":
        return layer.w_q.shape[1], layer.w_q.shape[0], 1
    return 0, 0, 0


def export(model: QModel, path: str | Path) -> int:
    """Write `model` to `path`. Returns the file size in bytes."""
    meta = model.meta
    mfcc, norm_mean, norm_std = meta["mfcc"], meta["norm_mean"], meta["norm_std"]
    in_ch, in_len = meta["input_shape"]
    body = bytearray()
    body += _FRONT.pack(
        mfcc["sr"], mfcc["n_fft"], mfcc["hop"], mfcc["n_mels"], mfcc["n_mfcc"],
        mfcc["fmin"], mfcc["fmax"], mfcc["log_eps"],
    )  # fmt: skip
    body += np.asarray(norm_mean, "<f4").reshape(-1).tobytes()
    body += np.asarray(norm_std, "<f4").reshape(-1).tobytes()
    for layer in model.layers:
        c_in, c_out, k = _layer_dims(layer)
        body += _LAYER.pack(
            TYPE_CODES[layer.kind], int(layer.relu), 0,
            c_in, c_out, k, layer.stride, layer.padding, layer.groups, 0,
            layer.in_q.zero_point, layer.out_q.zero_point,
            layer.in_q.scale, layer.out_q.scale,
        )  # fmt: skip
        if layer.w_q is not None:
            body += _pad4(layer.w_q.astype("<i1").tobytes())
            for arr in (layer.bias_q, layer.m0, layer.shift):
                body += np.asarray(arr, "<i4").tobytes()
    n_classes = model.layers[-1].w_q.shape[0]
    total = _HEADER.size + len(body) + 4
    header = _HEADER.pack(
        MAGIC, VERSION, len(model.layers), in_ch, in_len, n_classes, 0,
        model.in_q.scale, model.in_q.zero_point, total, 0,
    )  # fmt: skip
    data = header + bytes(body)
    data += struct.pack("<I", zlib.crc32(data))
    Path(path).write_bytes(data)
    return len(data)


def load(path: str | Path) -> QModel:
    """Parse a .wkch file back into a QModel (checks magic, version, size and CRC)."""
    data = Path(path).read_bytes()
    if len(data) < _HEADER.size + 4:
        raise ValueError("file too short")
    (crc,) = struct.unpack("<I", data[-4:])
    if zlib.crc32(data[:-4]) != crc:
        raise ValueError("CRC mismatch: file is corrupted")
    magic, ver, n_layers, in_ch, in_len, n_cls, _, in_s, in_zp, total, _ = _HEADER.unpack_from(data)
    if magic != MAGIC or ver != VERSION or total != len(data):
        raise ValueError("not a WakeChip v1 file")
    off = _HEADER.size
    sr, n_fft, hop, n_mels, n_mfcc, fmin, fmax, eps = _FRONT.unpack_from(data, off)
    off += _FRONT.size
    mean = np.frombuffer(data, "<f4", in_ch, off).reshape(-1, 1)
    std = np.frombuffer(data, "<f4", in_ch, off + 4 * in_ch).reshape(-1, 1)
    off += 8 * in_ch
    layers = []
    for _ in range(n_layers):
        t, flags, _, c_in, c_out, k, stride, pad, groups, _, zi, zo, si, so = _LAYER.unpack_from(
            data, off
        )
        off += _LAYER.size
        layer = QLayer(TYPE_NAMES[t], QParams(si, zi), QParams(so, zo), bool(flags & 1))
        layer.stride, layer.padding, layer.groups = stride, pad, groups
        if t != TYPE_CODES["avgpool"]:
            shape = (c_out, c_in // groups, k) if t == TYPE_CODES["conv"] else (c_out, c_in)
            n = int(np.prod(shape))
            layer.w_q = np.frombuffer(data, "<i1", n, off).reshape(shape).astype(np.int8)
            off += n + (-n % 4)
            arrs = [np.frombuffer(data, "<i4", c_out, off + 4 * c_out * j) for j in range(3)]
            layer.bias_q, layer.m0, layer.shift = (a.astype(np.int32) for a in arrs)
            off += 12 * c_out
        layers.append(layer)
    if off != len(data) - 4:
        raise ValueError("trailing bytes in file")
    meta = {
        "mfcc": {"sr": sr, "n_fft": n_fft, "hop": hop, "n_mels": n_mels, "n_mfcc": n_mfcc,
                 "fmin": fmin, "fmax": fmax, "log_eps": eps},
        "norm_mean": mean, "norm_std": std, "input_shape": (in_ch, in_len), "n_classes": n_cls,
    }  # fmt: skip
    return QModel(QParams(in_s, in_zp), layers, meta)


# ---------------------------------------------------------------- C reference runtime
def c_runtime():
    """Load csrc/wakechip.c (compiled on first use) for bit-exactness tests."""
    from ._clib import load as load_c

    lib = load_c("wakechip")
    lib.wk_run.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS"),
        ctypes.c_void_p, ctypes.c_size_t,
    ]  # fmt: skip
    lib.wk_run.restype = ctypes.c_int
    lib.wk_scratch_bytes.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.wk_scratch_bytes.restype = ctypes.c_long
    return lib


def run_c(blob: bytes, x_q: np.ndarray) -> np.ndarray:
    """Run the C runtime on int8 inputs (N, C, L) -> int8 logits (N, n_classes)."""
    lib = c_runtime()
    need = lib.wk_scratch_bytes(blob, len(blob))
    if need < 0:
        raise ValueError(f"wk_scratch_bytes failed with code {need}")
    scratch = ctypes.create_string_buffer(need)
    _, _, _, _, _, n_cls, *_ = _HEADER.unpack_from(blob)
    out = np.zeros((len(x_q), n_cls), np.int8)
    for i in range(len(x_q)):
        row = np.ascontiguousarray(x_q[i], dtype=np.int8)
        res = np.zeros(n_cls, np.int8)
        rc = lib.wk_run(blob, len(blob), row, res, ctypes.addressof(scratch), need)
        if rc != 0:
            raise RuntimeError(f"wk_run failed with code {rc}")
        out[i] = res
    return out
