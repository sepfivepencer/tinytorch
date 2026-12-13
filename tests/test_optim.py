"""Optimizers must follow the same update rule as PyTorch, step for step."""

import numpy as np
import pytest

import tinytorch.nn.functional as F
from tinytorch import Tensor, optim

torch = pytest.importorskip("torch")


def _run(make_ours, make_torch, steps=20, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((16, 4))
    y = rng.integers(0, 3, size=16)
    w0 = rng.standard_normal((4, 3))

    w = Tensor(w0.copy(), requires_grad=True)
    opt = make_ours([w])
    tw = torch.tensor(w0.copy(), requires_grad=True)
    topt = make_torch([tw])
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)

    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Tensor(x) @ w, y).backward()
        opt.step()
        topt.zero_grad()
        torch.nn.functional.cross_entropy(tx @ tw, ty).backward()
        topt.step()
    return w.data, tw.detach().numpy()


@pytest.mark.parametrize("kw", [{}, {"momentum": 0.9}, {"momentum": 0.9, "weight_decay": 1e-2}])
def test_sgd_matches_torch(kw):
    ours, ref = _run(
        lambda p: optim.SGD(p, lr=0.1, **kw), lambda p: torch.optim.SGD(p, lr=0.1, **kw)
    )
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kw", [{}, {"weight_decay": 1e-2}, {"betas": (0.8, 0.99)}])
def test_adam_matches_torch(kw):
    ours, ref = _run(
        lambda p: optim.Adam(p, lr=1e-2, **kw), lambda p: torch.optim.Adam(p, lr=1e-2, **kw)
    )
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)


def test_optimizer_skips_params_without_grad():
    a = Tensor(np.ones(2), requires_grad=True)
    b = Tensor(np.ones(2), requires_grad=True)
    opt = optim.Adam([a, b], lr=0.1)
    (a * 2.0).sum().backward()
    opt.step()
    assert np.array_equal(b.data, np.ones(2))
    assert not np.array_equal(a.data, np.ones(2))
