"""Tensor: a NumPy array plus the graph bookkeeping needed for reverse-mode autodiff.

Every op follows the same pattern:
  1. compute the forward value with NumPy,
  2. create the output Tensor, recording its parents,
  3. attach a `_backward` closure computing the vector-Jacobian product (VJP):
     given out.grad (dL/d out), add dL/d input to each parent's .grad.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Number

import numpy as np

from . import gemm
from .autograd import is_grad_enabled, topological_order, unbroadcast

Axis = int | tuple[int, ...] | None


def _noop() -> None:
    return None


class Tensor:
    # Make `ndarray * Tensor` call Tensor.__rmul__ instead of NumPy's elementwise loop.
    __array_priority__ = 1000

    def __init__(self, data, requires_grad: bool = False, dtype=None):
        if isinstance(data, Tensor):
            data = data.data
        keep = isinstance(data, np.ndarray | np.generic)
        arr = np.asarray(data)
        if dtype is None:
            # NumPy float arrays keep their precision (float64 for gradcheck); everything
            # else (Python floats and lists, ints, bools) becomes float32 for training.
            floating = np.issubdtype(arr.dtype, np.floating)
            dtype = arr.dtype if keep and floating else np.float32
        self.data: np.ndarray = np.array(arr, dtype=dtype)
        self.requires_grad: bool = requires_grad
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward: Callable[[], None] = _noop
        self._op: str = ""

    # ------------------------------------------------------------------ graph helpers
    @classmethod
    def _make(cls, data: np.ndarray, parents: tuple[Tensor, ...], op: str) -> Tensor:
        """Create an op output. Records the graph only if grad mode is on and needed."""
        out = Tensor(data, dtype=data.dtype)
        if is_grad_enabled() and any(p.requires_grad for p in parents):
            out.requires_grad = True
            out._parents = parents
            out._op = op
        return out

    def _accumulate(self, g: np.ndarray) -> None:
        """Add `g` into self.grad. A value used k times receives k contributions."""
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += g

    def _lift(self, x) -> Tensor:
        """Wrap a constant. Python numbers take self's dtype so float32 stays float32."""
        if isinstance(x, Tensor):
            return x
        if isinstance(x, Number):
            return Tensor(np.asarray(x, dtype=self.dtype))
        return Tensor(x)

    # ------------------------------------------------------------------ properties
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def is_leaf(self) -> bool:
        return not self._parents

    @property
    def T(self) -> Tensor:  # noqa: N802 (match NumPy / PyTorch naming)
        return self.transpose()

    def item(self) -> float:
        return self.data.item()

    def numpy(self) -> np.ndarray:
        return self.data

    def detach(self) -> Tensor:
        return Tensor(self.data.copy(), dtype=self.dtype)

    def zero_grad(self) -> None:
        self.grad = None

    def __repr__(self) -> str:
        op = f", op={self._op}" if self._op else ""
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad}{op})"

    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------------ backprop
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Fill .grad of every leaf that requires grad with d(self)/d(leaf).

        With no argument, self must hold a single value (a loss). Otherwise pass `grad`,
        the upstream gradient with the same shape as self.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("backward() without a grad argument needs a scalar output")
            grad = np.ones_like(self.data)
        grad = np.asarray(grad, dtype=self.dtype)
        if grad.shape != self.shape:
            raise ValueError(f"grad shape {grad.shape} does not match tensor shape {self.shape}")

        order = topological_order(self)
        self._accumulate(grad)
        for node in reversed(order):
            node._backward()
            if not node.is_leaf:
                node.grad = None  # intermediate grads are no longer needed: free memory

    # ------------------------------------------------------------------ elementwise binary
    def __add__(self, other) -> Tensor:
        other = self._lift(other)
        out = self._make(self.data + other.data, (self, other), "add")

        def _backward():
            # d(a+b)/da = 1: pass the gradient straight through.
            self._accumulate(unbroadcast(out.grad, self.shape))
            other._accumulate(unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __radd__(self, other) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        out = self._make(-self.data, (self,), "neg")

        def _backward():
            self._accumulate(-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other) -> Tensor:
        return self + (-self._lift(other))

    def __rsub__(self, other) -> Tensor:
        return self._lift(other) + (-self)

    def __mul__(self, other) -> Tensor:
        other = self._lift(other)
        out = self._make(self.data * other.data, (self, other), "mul")

        def _backward():
            # d(ab)/da = b, d(ab)/db = a  (elementwise, so the Jacobian is diagonal)
            self._accumulate(unbroadcast(out.grad * other.data, self.shape))
            other._accumulate(unbroadcast(out.grad * self.data, other.shape))

        out._backward = _backward
        return out

    def __rmul__(self, other) -> Tensor:
        return self * other

    def __truediv__(self, other) -> Tensor:
        other = self._lift(other)
        out = self._make(self.data / other.data, (self, other), "div")

        def _backward():
            # d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
            self._accumulate(unbroadcast(out.grad / other.data, self.shape))
            other._accumulate(unbroadcast(-out.grad * self.data / other.data**2, other.shape))

        out._backward = _backward
        return out

    def __rtruediv__(self, other) -> Tensor:
        return self._lift(other) / self

    def __pow__(self, p) -> Tensor:
        if not isinstance(p, Number):
            raise TypeError("Tensor ** p only supports a Python number exponent")
        out = self._make(self.data**p, (self,), f"pow{p}")

        def _backward():
            self._accumulate(out.grad * p * self.data ** (p - 1))

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ elementwise unary
    def exp(self) -> Tensor:
        out = self._make(np.exp(self.data), (self,), "exp")

        def _backward():
            self._accumulate(out.grad * out.data)  # d e^x / dx = e^x, reuse forward value

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = self._make(np.log(self.data), (self,), "log")

        def _backward():
            self._accumulate(out.grad / self.data)

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        out = self._make(np.tanh(self.data), (self,), "tanh")

        def _backward():
            self._accumulate(out.grad * (1.0 - out.data**2))

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            # Subgradient 0 at x == 0, same as PyTorch.
            self._accumulate(out.grad * (self.data > 0))

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ linear algebra
    def __matmul__(self, other) -> Tensor:
        other = self._lift(other)
        # gemm.matmul is np.matmul, or the stage 3 C GEMM if that backend is selected.
        out = self._make(gemm.matmul(self.data, other.data), (self, other), "matmul")

        def _backward():
            a, b, g = self.data, other.data, out.grad
            # Promote 1-D operands to matrices the way np.matmul does, so one formula
            # covers vec@mat, mat@vec, vec@vec, mat@mat and batched (..., m, k) @ (..., k, n).
            a2 = a[None, :] if a.ndim == 1 else a  # (k,) -> (1, k)
            b2 = b[:, None] if b.ndim == 1 else b  # (k,) -> (k, 1)
            if b.ndim == 1:
                g = g[..., None]
            if a.ndim == 1:
                g = g[..., None, :]
            # C = A B  =>  dL/dA = G B^T,  dL/dB = A^T G
            ga = gemm.matmul(g, np.swapaxes(b2, -1, -2))
            gb = gemm.matmul(np.swapaxes(a2, -1, -2), g)
            self._accumulate(unbroadcast(ga, a2.shape).reshape(a.shape))
            other._accumulate(unbroadcast(gb, b2.shape).reshape(b.shape))

        out._backward = _backward
        return out

    def __rmatmul__(self, other) -> Tensor:
        return self._lift(other) @ self

    def transpose(self, *axes: int) -> Tensor:
        axes_t = tuple(axes[0]) if len(axes) == 1 and isinstance(axes[0], Sequence) else axes
        perm = axes_t or tuple(reversed(range(self.ndim)))
        out = self._make(np.transpose(self.data, perm), (self,), "transpose")

        def _backward():
            self._accumulate(np.transpose(out.grad, np.argsort(perm)))  # inverse permutation

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ reductions
    def _expand_reduced(self, g: np.ndarray, axis: Axis, keepdims: bool) -> np.ndarray:
        """Reshape the grad of a reduction so it broadcasts back over self.shape."""
        if keepdims or axis is None:
            return g.reshape(self.data.sum(axis=axis, keepdims=True).shape)
        return np.expand_dims(g, axis)

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = self._expand_reduced(out.grad, axis, keepdims)
            self._accumulate(np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        n = self.size // max(self.data.sum(axis=axis, keepdims=keepdims).size, 1)
        return self.sum(axis=axis, keepdims=keepdims) / n

    def max(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        out = self._make(self.data.max(axis=axis, keepdims=keepdims), (self,), "max")

        def _backward():
            m = self.data.max(axis=axis, keepdims=True)
            mask = (self.data == m).astype(self.dtype)
            mask /= mask.sum(axis=axis, keepdims=True)  # split evenly between ties
            g = self._expand_reduced(out.grad, axis, keepdims)
            self._accumulate(g * mask)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ shape
    def reshape(self, *shape) -> Tensor:
        new_shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], Sequence) else shape
        out = self._make(self.data.reshape(new_shape), (self,), "reshape")

        def _backward():
            self._accumulate(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def __getitem__(self, idx) -> Tensor:
        if isinstance(idx, Tensor):
            idx = idx.data.astype(np.int64)
        out = self._make(self.data[idx], (self,), "getitem")

        def _backward():
            g = np.zeros_like(self.data)
            # add.at (not g[idx] += ...) so repeated indices accumulate correctly
            np.add.at(g, idx, out.grad)
            self._accumulate(g)

        out._backward = _backward
        return out
