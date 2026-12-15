"""Stateless neural-network functions: activations, losses and 1-D convolution."""

from __future__ import annotations

import numpy as np

from ..tensor import Tensor


# ---------------------------------------------------------------- activations
def relu(x: Tensor) -> Tensor:
    return x.relu()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """softmax(x)_i = exp(x_i) / sum_j exp(x_j), computed stably.

    The Jacobian of softmax is diag(s) - s s^T, so the VJP is s * (g - <g, s>).
    We never build the (n x n) Jacobian.
    """
    z = x.data - x.data.max(axis=axis, keepdims=True)  # shift: same result, no overflow
    e = np.exp(z)
    s = e / e.sum(axis=axis, keepdims=True)
    out = Tensor._make(s, (x,), "softmax")

    def _backward():
        g = out.grad
        x._accumulate(s * (g - (g * s).sum(axis=axis, keepdims=True)))

    out._backward = _backward
    return out


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """log softmax = x - logsumexp(x). VJP: g - softmax(x) * sum(g)."""
    z = x.data - x.data.max(axis=axis, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
    ls = z - lse
    out = Tensor._make(ls, (x,), "log_softmax")

    def _backward():
        g = out.grad
        x._accumulate(g - np.exp(ls) * g.sum(axis=axis, keepdims=True))

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, target) -> Tensor:
    """Mean cross-entropy between logits (N, C) and integer class targets (N,).

    Fused softmax + negative log-likelihood. The gradient collapses to the famous
    (softmax(logits) - one_hot(target)) / N, which is cheaper and more stable than
    backpropagating through softmax and log separately.
    """
    y = np.asarray(target.data if isinstance(target, Tensor) else target).astype(np.int64)
    n = logits.shape[0]
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(n), y].mean()
    out = Tensor._make(np.asarray(loss, dtype=logits.dtype), (logits,), "cross_entropy")

    def _backward():
        grad = np.exp(log_probs)
        grad[np.arange(n), y] -= 1.0
        logits._accumulate(grad * (out.grad / n))

    out._backward = _backward
    return out


# ---------------------------------------------------------------- normalisation
def batch_norm(
    x: Tensor,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Batch normalisation over (N, C) or (N, C, L), per channel C.

    Training: normalise with the batch mean/variance and update the running estimates in
    place (unbiased variance, like PyTorch). Eval: use the running estimates, so the layer
    becomes a fixed per-channel affine map (which stage 5 folds into the conv before it).

    Fused VJP, with xhat = (x - mean) / std and m = elements per channel:
        dx = (gamma / std) * (g - mean(g) - xhat * mean(g * xhat))
    """
    axes = (0,) if x.ndim == 2 else (0, 2)
    shape = (1, -1) if x.ndim == 2 else (1, -1, 1)
    if training:
        mean = x.data.mean(axis=axes)
        var = x.data.var(axis=axes)
        m = x.size // x.shape[1]
        running_mean *= 1 - momentum
        running_mean += momentum * mean
        running_var *= 1 - momentum
        running_var += momentum * var * m / max(m - 1, 1)
    else:
        mean, var = running_mean, running_var
    inv_std = (1.0 / np.sqrt(var + eps)).astype(x.dtype).reshape(shape)
    xhat = (x.data - mean.astype(x.dtype).reshape(shape)) * inv_std
    norm = Tensor._make(xhat, (x,), "batch_norm")

    def _backward():
        g = norm.grad
        if training:
            dx = g - g.mean(axis=axes, keepdims=True)
            dx -= xhat * (g * xhat).mean(axis=axes, keepdims=True)
            x._accumulate(dx * inv_std)
        else:
            x._accumulate(g * inv_std)

    norm._backward = _backward
    out = norm
    if weight is not None:
        out = out * weight.reshape(shape)
    if bias is not None:
        out = out + bias.reshape(shape)
    return out


def dropout(x: Tensor, p: float, training: bool, rng: np.random.Generator) -> Tensor:
    """Inverted dropout: zero each value with probability p, scale survivors by 1/(1-p),
    so the expected activation is unchanged and eval mode is the identity."""
    if not training or p == 0:
        return x
    mask = (rng.random(x.shape) >= p).astype(x.dtype) / (1.0 - p)
    return x * mask


# ---------------------------------------------------------------- convolution
def _out_len(length: int, kernel_size: int, stride: int, padding: int) -> int:
    return (length + 2 * padding - kernel_size) // stride + 1


def im2col1d(x: np.ndarray, kernel_size: int, stride: int = 1, padding: int = 0) -> np.ndarray:
    """(N, C, L) -> (N, L_out, C, K): every sliding window laid out as one row.

    After this, convolution is a plain matrix multiply of the windows with the kernels.
    The windows overlap, so the column matrix is ~K times bigger than x: we trade
    memory for one big fast GEMM (which stage 3 makes even faster).
    """
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(xp, kernel_size, axis=2)  # N,C,L',K
    windows = windows[:, :, ::stride, :]
    return np.ascontiguousarray(windows.transpose(0, 2, 1, 3))


def col2im1d(
    cols: np.ndarray, x_shape: tuple, kernel_size: int, stride: int = 1, padding: int = 0
) -> np.ndarray:
    """Adjoint of im2col1d: scatter-add each window's gradient back to where it came from.

    An input sample covered by several overlapping windows receives the sum of their
    gradients (the chain rule's "a value used k times gets k contributions").
    """
    n, c, length = x_shape
    l_out = cols.shape[1]
    dxp = np.zeros((n, c, length + 2 * padding), dtype=cols.dtype)
    cols_t = cols.transpose(0, 2, 3, 1)  # N, C, K, L_out
    for k in range(kernel_size):  # K is tiny (3..10), so this loop is cheap
        dxp[:, :, k : k + stride * l_out : stride] += cols_t[:, :, k, :]
    return dxp[:, :, padding : padding + length] if padding else dxp


def _im2col_op(x: Tensor, kernel_size: int, stride: int, padding: int) -> Tensor:
    out = Tensor._make(im2col1d(x.data, kernel_size, stride, padding), (x,), "im2col")

    def _backward():
        x._accumulate(col2im1d(out.grad, x.shape, kernel_size, stride, padding))

    out._backward = _backward
    return out


def conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
) -> Tensor:
    """1-D convolution (really cross-correlation, like every DL framework).

    x: (N, C_in, L), weight: (C_out, C_in // groups, K), bias: (C_out,)
    returns (N, C_out, L_out).

    groups == C_in == C_out is a depthwise convolution (each channel has its own filter),
    the building block of the DS-CNN wake-word model in stage 4.
    """
    n, c_in, _ = x.shape
    c_out, c_in_g, k = weight.shape
    if c_in % groups or c_out % groups or c_in // groups != c_in_g:
        raise ValueError("channels must be divisible by groups and match the weight shape")
    g, c_out_g = groups, c_out // groups

    cols = _im2col_op(x, k, stride, padding)  # N, L_out, C_in, K
    l_out = cols.shape[1]
    if groups == c_in == c_out:
        # Depthwise: each channel has one K-tap filter. A batched matmul here would be
        # N*C tiny (L_out x K) @ (K x 1) products; a broadcast multiply + sum is faster.
        out = (cols * weight.reshape(1, 1, c_out, k)).sum(axis=-1).transpose(0, 2, 1)
        return out + bias.reshape(1, c_out, 1) if bias is not None else out
    cols = cols.reshape(n, l_out, g, c_in_g * k).transpose(0, 2, 1, 3)  # N, G, L_out, Cg*K
    w = weight.reshape(g, c_out_g, c_in_g * k).transpose(0, 2, 1)  # G, Cg*K, Cout_g
    out = cols @ w  # N, G, L_out, Cout_g   (batched GEMM, broadcast over N)
    out = out.transpose(0, 1, 3, 2).reshape(n, c_out, l_out)
    if bias is not None:
        out = out + bias.reshape(1, c_out, 1)
    return out
