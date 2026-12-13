"""Every op must agree with central differences. This is the core stage 1 guarantee."""

import numpy as np
import pytest

from tinytorch import Tensor, gradcheck

# (name, input shapes, function, positive inputs?)
CASES = [
    ("add", [(3, 4), (3, 4)], lambda a, b: a + b, False),
    ("add_broadcast_row", [(3, 4), (4,)], lambda a, b: a + b, False),
    ("add_broadcast_col", [(3, 4), (3, 1)], lambda a, b: a + b, False),
    ("add_scalar", [(3,)], lambda a: a + 2.0, False),
    ("radd_scalar", [(3,)], lambda a: 2.0 + a, False),
    ("sub", [(3, 4), (4,)], lambda a, b: a - b, False),
    ("rsub", [(3,)], lambda a: 1.0 - a, False),
    ("neg", [(3, 4)], lambda a: -a, False),
    ("mul", [(3, 4), (3, 4)], lambda a, b: a * b, False),
    ("mul_broadcast", [(2, 3, 4), (3, 1)], lambda a, b: a * b, False),
    ("div", [(3, 4), (3, 4)], lambda a, b: a / b, True),
    ("rdiv", [(3,)], lambda a: 2.0 / a, True),
    ("pow_2", [(3, 4)], lambda a: a**2, False),
    ("pow_3", [(3, 4)], lambda a: a**3, False),
    ("pow_frac", [(3, 4)], lambda a: a**0.5, True),
    ("pow_neg", [(3, 4)], lambda a: a**-1.5, True),
    ("exp", [(3, 4)], lambda a: a.exp(), False),
    ("log", [(3, 4)], lambda a: a.log(), True),
    ("tanh", [(3, 4)], lambda a: a.tanh(), False),
    ("relu", [(3, 4)], lambda a: a.relu(), False),
    ("matmul_2d", [(2, 3), (3, 4)], lambda a, b: a @ b, False),
    ("matmul_vec_right", [(2, 3), (3,)], lambda a, b: a @ b, False),
    ("matmul_vec_left", [(3,), (3, 4)], lambda a, b: a @ b, False),
    ("matmul_dot", [(3,), (3,)], lambda a, b: a @ b, False),
    ("matmul_batched", [(5, 2, 3), (5, 3, 4)], lambda a, b: a @ b, False),
    ("matmul_batched_bcast", [(5, 2, 3), (3, 4)], lambda a, b: a @ b, False),
    ("sum_all", [(3, 4)], lambda a: a.sum(), False),
    ("sum_axis0", [(3, 4)], lambda a: a.sum(axis=0), False),
    ("sum_axis1_keep", [(3, 4)], lambda a: a.sum(axis=1, keepdims=True), False),
    ("sum_neg_axis", [(2, 3, 4)], lambda a: a.sum(axis=-1), False),
    ("sum_tuple_axis", [(2, 3, 4)], lambda a: a.sum(axis=(0, 2)), False),
    ("mean_all", [(3, 4)], lambda a: a.mean(), False),
    ("mean_axis", [(3, 4)], lambda a: a.mean(axis=0), False),
    ("max_all", [(3, 4)], lambda a: a.max(), False),
    ("max_axis", [(3, 4)], lambda a: a.max(axis=1), False),
    ("max_axis_keep", [(2, 3, 4)], lambda a: a.max(axis=0, keepdims=True), False),
    ("reshape", [(3, 4)], lambda a: a.reshape(2, 6), False),
    ("reshape_tuple", [(3, 4)], lambda a: a.reshape((4, 3)), False),
    ("transpose_T", [(3, 4)], lambda a: a.T, False),
    ("transpose_axes", [(2, 3, 4)], lambda a: a.transpose(2, 0, 1), False),
    ("getitem_slice", [(4, 5)], lambda a: a[1:3, ::2], False),
    ("getitem_int", [(4, 5)], lambda a: a[2], False),
    ("getitem_fancy_repeat", [(4,)], lambda a: a[np.array([0, 2, 2, 3])], False),
]


@pytest.mark.parametrize("name, shapes, fn, positive", CASES, ids=[c[0] for c in CASES])
def test_op_gradcheck(rng, name, shapes, fn, positive):
    inputs = []
    for s in shapes:
        x = rng.standard_normal(s)
        if positive:
            x = np.abs(x) + 0.5
        inputs.append(Tensor(x, requires_grad=True))
    # Weight the output by a fixed random tensor so the upstream grad is not all ones.
    probe = fn(*inputs).data
    w = Tensor(rng.standard_normal(probe.shape))
    gradcheck(lambda *xs: (fn(*xs) * w).sum(), inputs)


def test_composite_mlp_loss(randt):
    def loss(x, w1, b1, w2):
        h = (x @ w1 + b1).tanh()
        logits = h @ w2
        m = logits.max(axis=1, keepdims=True)
        z = logits - m
        logsumexp = z.exp().sum(axis=1, keepdims=True).log()
        return -(z - logsumexp)[:, 0].mean()  # cross-entropy with target class 0

    gradcheck(loss, [randt(4, 3), randt(3, 5), randt(5), randt(5, 2)])


def test_gradcheck_catches_a_wrong_gradient(randt):
    class Bad(Tensor):
        def exp(self):
            out = super().exp()
            out._backward = lambda: self._accumulate(out.grad * 2 * out.data)  # wrong
            return out

    x = Bad(np.array([0.1, 0.2]), requires_grad=True)
    with pytest.raises(AssertionError):
        gradcheck(lambda a: a.exp().sum(), [x])
