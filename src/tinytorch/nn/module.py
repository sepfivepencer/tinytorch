"""Module: a container that owns Parameters and sub-Modules (like torch.nn.Module)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..tensor import Tensor


class Parameter(Tensor):
    """A Tensor that a Module registers as learnable. Always requires grad."""

    def __init__(self, data, dtype=np.float32):
        super().__init__(data, requires_grad=True, dtype=dtype)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.shape}, dtype={self.dtype})"


class Buffer(Tensor):
    """Module state that is saved in state_dict but not trained (e.g. BatchNorm running
    statistics). Never requires grad, never returned by parameters()."""

    def __init__(self, data, dtype=np.float32):
        super().__init__(data, requires_grad=False, dtype=dtype)

    def __repr__(self) -> str:
        return f"Buffer(shape={self.shape}, dtype={self.dtype})"


class Module:
    training: bool = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):  # pragma: no cover - abstract
        raise NotImplementedError

    # Discovery is by attribute scan: any Parameter or Module stored on self counts.
    def named_children(self) -> Iterator[tuple[str, Module]]:
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield name, value

    def modules(self) -> Iterator[Module]:
        yield self
        for _, child in self.named_children():
            yield from child.modules()

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        for name, value in vars(self).items():
            if isinstance(value, Parameter):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix + name + ".")

    def named_buffers(self, prefix: str = "") -> Iterator[tuple[str, Buffer]]:
        for name, value in vars(self).items():
            if isinstance(value, Buffer):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_buffers(prefix + name + ".")

    def parameters(self) -> Iterator[Parameter]:
        for _, p in self.named_parameters():
            yield p

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> Module:
        for m in self.modules():
            m.training = mode
        return self

    def eval(self) -> Module:
        return self.train(False)

    def _state_tensors(self, prefix: str = "") -> dict[str, Tensor]:
        # Parameters and buffers in attribute order, module by module (like PyTorch).
        out: dict[str, Tensor] = {}
        for name, value in vars(self).items():
            if isinstance(value, Parameter | Buffer):
                out[prefix + name] = value
            elif isinstance(value, Module):
                out.update(value._state_tensors(prefix + name + "."))
        return out

    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: t.data.copy() for name, t in self._state_tensors().items()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = self._state_tensors()
        if params.keys() != state.keys():
            raise KeyError(f"state_dict keys mismatch: {set(params) ^ set(state)}")
        for name, p in params.items():
            if p.shape != state[name].shape:
                raise ValueError(f"{name}: shape {state[name].shape} != {p.shape}")
            p.data[...] = state[name]

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())
