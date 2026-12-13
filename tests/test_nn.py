"""Stage 2 layers and losses: gradchecks plus forward/backward parity with PyTorch."""

import numpy as np
import pytest

import tinytorch.nn as nn
import tinytorch.nn.functional as F
from tinytorch import Tensor, gradcheck


def t64(rng, *shape):
    return Tensor(rng.standard_normal(shape), requires_grad=True)


# ---------------------------------------------------------------- Module plumbing
def test_module_collects_nested_parameters():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    params = list(model.parameters())
    assert len(params) == 4
    assert sum(p.size for p in params) == 4 * 8 + 8 + 8 * 2 + 2
    names = [n for n, _ in model.named_parameters()]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]


def test_parameters_are_float32_and_require_grad():
    lin = nn.Linear(3, 2)
    assert lin.weight.dtype == np.float32
    assert lin.weight.requires_grad


def test_zero_grad_and_state_dict_roundtrip():
    a, b = nn.Linear(3, 2), nn.Linear(3, 2)
    b.load_state_dict(a.state_dict())
    assert np.array_equal(a.weight.data, b.weight.data)
    a(Tensor(np.ones((1, 3), np.float32))).sum().backward()
    assert a.weight.grad is not None
    a.zero_grad()
    assert a.weight.grad is None


def test_train_eval_flags_propagate():
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    model.eval()
    assert all(not m.training for m in model.modules())
    model.train()
    assert all(m.training for m in model.modules())


# ---------------------------------------------------------------- gradchecks (float64)
def test_softmax_gradcheck(rng):
    w = Tensor(rng.standard_normal((3, 5)))
    gradcheck(lambda x: (F.softmax(x, axis=1) * w).sum(), [t64(rng, 3, 5)])


def test_log_softmax_gradcheck(rng):
    w = Tensor(rng.standard_normal((3, 5)))
    gradcheck(lambda x: (F.log_softmax(x, axis=1) * w).sum(), [t64(rng, 3, 5)])


def test_cross_entropy_gradcheck(rng):
    y = np.array([0, 4, 2])
    gradcheck(lambda x: F.cross_entropy(x, y), [t64(rng, 3, 5)])


def test_softmax_is_stable_for_huge_logits():
    x = Tensor(np.array([[1000.0, 1000.0, -1000.0]]))
    s = F.softmax(x, axis=1).data
    assert np.all(np.isfinite(s))
    assert np.allclose(s, [[0.5, 0.5, 0.0]])
    loss = F.cross_entropy(x, np.array([0]))
    assert np.isclose(loss.item(), np.log(2))


@pytest.mark.parametrize("stride, padding, groups", [(1, 0, 1), (2, 1, 1), (1, 2, 2), (1, 1, 4)])
def test_conv1d_gradcheck(rng, stride, padding, groups):
    x = t64(rng, 2, 4, 7)
    w = t64(rng, 4, 4 // groups, 3)
    b = t64(rng, 4)

    def f(x, w, b):
        out = F.conv1d(x, w, b, stride=stride, padding=padding, groups=groups)
        return (out * out).sum()

    gradcheck(f, [x, w, b])


def test_im2col_col2im_are_adjoint(rng):
    # <im2col(x), c> == <x, col2im(c)>: col2im is exactly the transpose (VJP) of im2col.
    x = rng.standard_normal((2, 3, 9))
    cols = F.im2col1d(x, kernel_size=3, stride=2, padding=1)
    c = rng.standard_normal(cols.shape)
    back = F.col2im1d(c, x.shape, kernel_size=3, stride=2, padding=1)
    assert np.isclose(np.sum(cols * c), np.sum(x * back))


# ---------------------------------------------------------------- parity with PyTorch
torch = pytest.importorskip("torch")


def _to_torch(a):
    return torch.tensor(np.asarray(a), requires_grad=True)


def test_linear_matches_torch(rng):
    lin = nn.Linear(5, 3)
    x = Tensor(rng.standard_normal((4, 5)).astype(np.float32), requires_grad=True)
    out = lin(x)
    (out * out).sum().backward()

    tl = torch.nn.Linear(5, 3)
    with torch.no_grad():
        tl.weight.copy_(torch.from_numpy(lin.weight.data))
        tl.bias.copy_(torch.from_numpy(lin.bias.data))
    tx = _to_torch(x.data)
    tout = tl(tx)
    (tout * tout).sum().backward()

    np.testing.assert_allclose(out.data, tout.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lin.weight.grad, tl.weight.grad.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("stride, padding, groups", [(1, 0, 1), (2, 1, 1), (1, 1, 8)])
def test_conv1d_matches_torch(rng, stride, padding, groups):
    conv = nn.Conv1d(8, 8, kernel_size=3, stride=stride, padding=padding, groups=groups)
    x = Tensor(rng.standard_normal((2, 8, 20)).astype(np.float32), requires_grad=True)
    out = conv(x)
    (out * out).sum().backward()

    tc = torch.nn.Conv1d(8, 8, 3, stride=stride, padding=padding, groups=groups)
    with torch.no_grad():
        tc.weight.copy_(torch.from_numpy(conv.weight.data))
        tc.bias.copy_(torch.from_numpy(conv.bias.data))
    tx = _to_torch(x.data)
    tout = tc(tx)
    (tout * tout).sum().backward()

    np.testing.assert_allclose(out.data, tout.detach().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(conv.weight.grad, tc.weight.grad.numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(conv.bias.grad, tc.bias.grad.numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-3, atol=1e-3)


def test_cross_entropy_matches_torch(rng):
    logits = rng.standard_normal((6, 10))
    y = rng.integers(0, 10, size=6)
    x = Tensor(logits, requires_grad=True)
    loss = F.cross_entropy(x, y)
    loss.backward()
    tx = _to_torch(logits)
    tloss = torch.nn.functional.cross_entropy(tx, torch.from_numpy(y))
    tloss.backward()
    assert np.isclose(loss.item(), tloss.item(), rtol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-10, atol=1e-12)
