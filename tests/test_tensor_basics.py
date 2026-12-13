import numpy as np
import pytest

from tinytorch import Tensor


def test_construct_from_list_is_float32():
    t = Tensor([[1, 2], [3, 4]])
    assert t.shape == (2, 2)
    assert t.dtype == np.float32
    assert t.ndim == 2
    assert t.size == 4


def test_construct_from_tensor_shares_nothing_surprising():
    a = Tensor([1.0, 2.0])
    b = Tensor(a)
    assert np.array_equal(a.data, b.data)


def test_defaults():
    t = Tensor(3.0)
    assert t.requires_grad is False
    assert t.grad is None
    assert t.is_leaf


def test_item_and_numpy():
    t = Tensor([[5.0]])
    assert t.item() == 5.0
    assert isinstance(t.numpy(), np.ndarray)


def test_repr_mentions_grad():
    assert "requires_grad=True" in repr(Tensor([1.0], requires_grad=True))


def test_forward_values_match_numpy(rng):
    a_np, b_np = rng.standard_normal((3, 4)), rng.standard_normal((4, 2))
    a, b = Tensor(a_np), Tensor(b_np)
    assert np.allclose((a @ b).data, a_np @ b_np)
    assert np.allclose((a * 2 - 1).data, a_np * 2 - 1)
    assert np.allclose((a / 3).data, a_np / 3)
    assert np.allclose((2 / (a + 10)).data, 2 / (a_np + 10))
    assert np.allclose((1 - a).data, 1 - a_np)
    assert np.allclose(a.T.data, a_np.T)
    assert np.allclose(a.sum(axis=1).data, a_np.sum(axis=1))
    assert np.allclose(a.max().data, a_np.max())
    assert np.allclose(a.relu().data, np.maximum(a_np, 0))
    assert np.allclose(a[1:, ::2].data, a_np[1:, ::2])


def test_numpy_array_on_left_dispatches_to_tensor(rng):
    a = Tensor(rng.standard_normal(3), requires_grad=True)
    out = np.ones(3) * a
    assert isinstance(out, Tensor)


def test_pow_requires_scalar_exponent():
    with pytest.raises(TypeError):
        Tensor([1.0]) ** Tensor([2.0])


def test_detach_cuts_graph():
    a = Tensor([1.0, 2.0], requires_grad=True)
    d = (a * 2).detach()
    assert not d.requires_grad
    assert d.is_leaf


def test_float_arrays_keep_their_dtype():
    assert Tensor(np.zeros(2, np.float64)).dtype == np.float64
    assert Tensor(np.zeros(2, np.float32)).dtype == np.float32
    assert Tensor(np.zeros(2, np.int64)).dtype == np.float32


def test_float32_stays_float32_through_ops():
    a = Tensor(np.ones(3, np.float32), requires_grad=True)
    out = (a * 2.0 + 1.0).exp().sum() / 3
    out.backward()
    assert out.dtype == np.float32
    assert a.grad.dtype == np.float32
