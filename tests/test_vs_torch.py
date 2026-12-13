"""Compare against PyTorch on a small MLP. Skipped when torch is not installed."""

import numpy as np
import pytest

from tinytorch import Tensor

torch = pytest.importorskip("torch")


def test_mlp_grads_match_torch(rng):
    x = rng.standard_normal((8, 4))
    w1, b1 = rng.standard_normal((4, 16)), rng.standard_normal(16)
    w2 = rng.standard_normal((16, 3))

    def forward(lib_x, lib_w1, lib_b1, lib_w2):
        h = (lib_x @ lib_w1 + lib_b1).relu()
        return ((h @ lib_w2).tanh() ** 2).mean()

    ours = [Tensor(a, requires_grad=True) for a in (x, w1, b1, w2)]
    forward(*ours).backward()

    ref = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (x, w1, b1, w2)]
    forward(*ref).backward()

    for o, r in zip(ours, ref, strict=True):
        np.testing.assert_allclose(o.grad, r.grad.numpy(), rtol=1e-10, atol=1e-12)
