"""Matrix multiply backends: NumPy (BLAS) or TinyTorch's own C GEMM.

    import tinytorch
    tinytorch.gemm.sgemm(a, b)               # C kernel directly (float32, 2-D)
    tinytorch.set_matmul_backend("c")        # make Tensor @ and conv1d use it

`matmul(a, b)` is what Tensor.__matmul__ calls, forward and backward. With the "c"
backend it routes float32 products to `sgemm` and anything else (float64 gradchecks,
integer arrays) to NumPy, so switching backends never changes results beyond float32
rounding.
"""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager

import numpy as np

from ._clib import CLibError, load

_lib: ctypes.CDLL | None = None
_lib_error: str | None = None
_backend = "numpy"

_f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def _get_lib() -> ctypes.CDLL:
    global _lib, _lib_error
    if _lib is None and _lib_error is None:
        try:
            lib = load("gemm")
        except (CLibError, OSError) as e:
            _lib_error = str(e)
        else:
            c_int = ctypes.c_int
            mat = [c_int, c_int, c_int, _f32p, c_int, _f32p, c_int, _f32p, c_int]
            lib.tt_sgemm_naive.argtypes = mat
            lib.tt_sgemm_naive.restype = None
            lib.tt_sgemm_blocked.argtypes = mat
            lib.tt_sgemm_blocked.restype = c_int
            lib.tt_sgemm.argtypes = [*mat, c_int]
            lib.tt_sgemm.restype = c_int
            _lib = lib
    if _lib is None:
        raise CLibError(_lib_error or "C GEMM unavailable")
    return _lib


def available() -> bool:
    """True if the C GEMM compiled and loaded on this machine."""
    try:
        _get_lib()
    except CLibError:
        return False
    return True


def default_threads() -> int:
    env = os.environ.get("TINYTORCH_NUM_THREADS")
    return int(env) if env else (os.cpu_count() or 1)


def sgemm(a: np.ndarray, b: np.ndarray, variant: str = "simd", threads: int | None = None):
    """C = A @ B for 2-D float32 arrays using the C kernels.

    variant: "naive" (triple loop), "blocked" (cache blocking + packing, scalar),
             "simd" (blocked + vector micro-kernel, multi-threaded).
    """
    lib = _get_lib()
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"sgemm needs (m, k) @ (k, n), got {a.shape} @ {b.shape}")
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    (m, k), n = a.shape, b.shape[1]
    c = np.empty((m, n), dtype=np.float32)
    if variant == "naive":
        lib.tt_sgemm_naive(m, n, k, a, k, b, n, c, n)
        return c
    if variant == "blocked":
        rc = lib.tt_sgemm_blocked(m, n, k, a, k, b, n, c, n)
    elif variant == "simd":
        t = default_threads() if threads is None else threads
        # Give each thread at least ~8 MFLOP; below that, start-up costs more than it saves.
        t = max(1, min(t, (2 * m * n * k) // 8_000_000))
        rc = lib.tt_sgemm(m, n, k, a, k, b, n, c, n, t)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    if rc != 0:
        raise MemoryError("tt_sgemm could not allocate packing buffers")
    return c


# ---------------------------------------------------------------- backend switch
def set_matmul_backend(name: str) -> None:
    """'numpy' (default, BLAS) or 'c' (TinyTorch's GEMM)."""
    global _backend
    if name not in ("numpy", "c"):
        raise ValueError("backend must be 'numpy' or 'c'")
    if name == "c":
        _get_lib()  # fail loudly now, not in the middle of training
    _backend = name


def get_matmul_backend() -> str:
    return _backend


@contextmanager
def matmul_backend(name: str):
    previous = _backend
    set_matmul_backend(name)
    try:
        yield
    finally:
        set_matmul_backend(previous)


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.matmul semantics (1-D, 2-D and broadcast batched), dispatched to the backend."""
    if _backend == "numpy" or a.dtype != np.float32 or b.dtype != np.float32:
        return a @ b
    if a.ndim == 1 or b.ndim == 1:
        a2 = a[None, :] if a.ndim == 1 else a
        b2 = b[:, None] if b.ndim == 1 else b
        out = matmul(a2, b2)
        if b.ndim == 1:
            out = out[..., 0]
        if a.ndim == 1:
            out = out[..., 0, :] if out.ndim >= 2 else out[0]
        return out
    if a.ndim == 2 and b.ndim == 2:
        return sgemm(a, b)
    if b.ndim <= a.ndim and all(d == 1 for d in b.shape[:-2]):
        b = b.reshape(b.shape[-2:])
    if b.ndim == 2:
        # (..., m, k) @ (k, n): fold the batch into rows, one big GEMM instead of many small.
        return sgemm(a.reshape(-1, a.shape[-1]), b).reshape(*a.shape[:-1], b.shape[-1])
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_b = np.broadcast_to(a, (*batch, *a.shape[-2:])).reshape(-1, *a.shape[-2:])
    b_b = np.broadcast_to(b, (*batch, *b.shape[-2:])).reshape(-1, *b.shape[-2:])
    out = np.empty((a_b.shape[0], a.shape[-2], b.shape[-1]), dtype=np.float32)
    for i in range(a_b.shape[0]):
        out[i] = sgemm(a_b[i], b_b[i])
    return out.reshape(*batch, a.shape[-2], b.shape[-1])
