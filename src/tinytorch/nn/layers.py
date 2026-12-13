"""Layers built from autograd ops. Shapes and init follow PyTorch so weights can be compared."""

from __future__ import annotations

import numpy as np

from ..tensor import Tensor
from . import functional as F
from .module import Module, Parameter

_rng = np.random.default_rng()


def manual_seed(seed: int) -> None:
    """Make parameter initialisation reproducible."""
    global _rng
    _rng = np.random.default_rng(seed)


def _uniform(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
    # PyTorch's default (Kaiming-uniform with a=sqrt(5)) reduces to U(-1/sqrt(fan_in), +).
    # It keeps the variance of activations roughly constant from layer to layer.
    bound = 1.0 / np.sqrt(fan_in)
    return _rng.uniform(-bound, bound, size=shape).astype(np.float32)


class Linear(Module):
    """y = x W^T + b, with W of shape (out_features, in_features)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features, self.out_features = in_features, out_features
        self.weight = Parameter(_uniform((out_features, in_features), in_features))
        self.bias = Parameter(_uniform((out_features,), in_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T
        return out + self.bias if self.bias is not None else out

    def __repr__(self) -> str:
        return f"Linear({self.in_features}, {self.out_features})"


class Conv1d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = True,
    ):
        self.stride, self.padding, self.groups = stride, padding, groups
        fan_in = in_channels // groups * kernel_size
        self.weight = Parameter(
            _uniform((out_channels, in_channels // groups, kernel_size), fan_in)
        )
        self.bias = Parameter(_uniform((out_channels,), fan_in)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return F.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.groups)

    def __repr__(self) -> str:
        c_out, c_in_g, k = self.weight.shape
        return (
            f"Conv1d({c_in_g * self.groups}, {c_out}, kernel_size={k}, stride={self.stride}, "
            f"padding={self.padding}, groups={self.groups})"
        )


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Softmax(Module):
    def __init__(self, axis: int = -1):
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return F.softmax(x, self.axis)


class Flatten(Module):
    """(N, ...) -> (N, prod(...))"""

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], -1)


class Sequential(Module):
    def __init__(self, *layers: Module):
        for i, layer in enumerate(layers):
            setattr(self, str(i), layer)
        self._n = len(layers)

    def __getitem__(self, i: int) -> Module:
        return getattr(self, str(i))

    def __len__(self) -> int:
        return self._n

    def forward(self, x: Tensor) -> Tensor:
        for i in range(self._n):
            x = self[i](x)
        return x

    def __repr__(self) -> str:
        inner = "\n".join(f"  ({i}): {self[i]!r}" for i in range(self._n))
        return f"Sequential(\n{inner}\n)"
