"""Numerical gradient checking with central differences.

(f(x + eps) - f(x - eps)) / (2 eps) = f'(x) + O(eps^2). In float64 with eps = 1e-6 that
is accurate to about 1e-9, which is good enough to catch any wrong VJP formula.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .tensor import Tensor


def numerical_grad(
    f: Callable[..., Tensor], inputs: list[Tensor], eps: float = 1e-6
) -> list[np.ndarray]:
    """Perturb one element of one input at a time and measure the change in f."""
    grads = []
    for x in inputs:
        g = np.zeros_like(x.data)
        for i in np.ndindex(x.shape):
            old = x.data[i]
            x.data[i] = old + eps
            plus = f(*inputs).item()
            x.data[i] = old - eps
            minus = f(*inputs).item()
            x.data[i] = old
            g[i] = (plus - minus) / (2 * eps)
        grads.append(g)
    return grads


def gradcheck(
    f: Callable[..., Tensor],
    inputs: list[Tensor],
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> bool:
    """Check autograd grads of the scalar f(*inputs) against numerical grads.

    Returns True, or raises AssertionError naming the first input that disagrees.
    """
    for x in inputs:
        if x.dtype != np.float64:
            raise TypeError("gradcheck needs float64 inputs; float32 is too imprecise")
        x.zero_grad()
    f(*inputs).backward()
    analytic = [np.zeros_like(x.data) if x.grad is None else x.grad.copy() for x in inputs]
    numeric = numerical_grad(f, inputs, eps)
    for k, (a, n) in enumerate(zip(analytic, numeric, strict=True)):
        if not np.allclose(a, n, rtol=rtol, atol=atol):
            err = np.max(np.abs(a - n))
            raise AssertionError(
                f"gradcheck failed for input {k}: max abs error {err:.3e}\n"
                f"autograd:\n{a}\nnumerical:\n{n}"
            )
    return True
