import numpy as np
import pytest

from tinytorch import Tensor, is_grad_enabled, no_grad, unbroadcast


@pytest.mark.parametrize(
    "gshape, target",
    [
        ((4, 3), (3,)),
        ((4, 3), (4, 1)),
        ((4, 3), (1, 3)),
        ((2, 4, 3), ()),
        ((2, 4, 3), (4, 3)),
        ((2, 4, 3), (2, 1, 3)),
        ((4, 3), (4, 3)),
    ],
)
def test_unbroadcast(rng, gshape, target):
    g = rng.standard_normal(gshape)
    out = unbroadcast(g, target)
    assert out.shape == target
    assert np.isclose(out.sum(), g.sum())


def test_scalar_seed_is_one():
    x = Tensor(3.0, requires_grad=True)
    x.backward()
    assert x.grad == 1.0


def test_value_used_twice_accumulates(randt):
    x = randt(4)
    (x * x).sum().backward()
    assert np.allclose(x.grad, 2 * x.data)


def test_diamond_graph(randt):
    x = randt(3)
    a = x * 2.0
    b = x * x
    (a * b).sum().backward()  # sum(2x^3) -> 6x^2
    assert np.allclose(x.grad, 6 * x.data**2)


def test_long_chain_no_recursion_error():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(20_000):
        y = y * 1.0
    y.backward()
    assert x.grad == 1.0


def test_backward_twice_accumulates(randt):
    x = randt(3)
    (x * 3.0).sum().backward()
    (x * 3.0).sum().backward()
    assert np.allclose(x.grad, 6.0)


def test_zero_grad(randt):
    x = randt(3)
    (x * 3.0).sum().backward()
    x.zero_grad()
    assert x.grad is None


def test_non_scalar_backward_needs_grad(randt):
    x = randt(3)
    with pytest.raises(RuntimeError):
        (x * 2.0).backward()


def test_non_scalar_backward_with_explicit_grad(randt):
    x = randt(3)
    (x * 2.0).backward(np.array([1.0, 10.0, 100.0]))
    assert np.allclose(x.grad, [2.0, 20.0, 200.0])


def test_explicit_grad_shape_checked(randt):
    with pytest.raises(ValueError):
        (randt(3) * 2.0).backward(np.ones(4))


def test_backward_on_non_grad_tensor_raises():
    with pytest.raises(RuntimeError):
        Tensor(1.0).backward()


def test_constants_get_no_grad(randt):
    x = randt(3)
    c = Tensor(np.ones(3))
    (x * c).sum().backward()
    assert c.grad is None


def test_intermediate_grads_are_freed_but_leaves_kept(randt):
    x = randt(3)
    y = x * 2.0
    y.sum().backward()
    assert x.grad is not None
    assert y.grad is None  # like PyTorch: only leaves keep .grad


def test_no_grad_builds_no_graph(randt):
    x = randt(3)
    assert is_grad_enabled()
    with no_grad():
        assert not is_grad_enabled()
        y = x * 2.0 + 1.0
    assert is_grad_enabled()
    assert not y.requires_grad
    assert y.is_leaf


def test_no_grad_restores_on_exception():
    with pytest.raises(ZeroDivisionError), no_grad():
        raise ZeroDivisionError
    assert is_grad_enabled()
