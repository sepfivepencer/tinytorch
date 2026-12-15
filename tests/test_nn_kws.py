"""Stage 4 layers: BatchNorm1d, Dropout, global average pooling, fast depthwise conv."""

import numpy as np
import pytest

import tinytorch.nn as nn
import tinytorch.nn.functional as F
from tinytorch import Tensor, gradcheck, no_grad


def t64(rng, *shape):
    return Tensor(rng.standard_normal(shape), requires_grad=True)


def test_batchnorm_gradcheck_train_mode(rng):
    w, b = t64(rng, 4), t64(rng, 4)
    rm, rv = np.zeros(4), np.ones(4)
    proj = Tensor(rng.standard_normal((3, 4, 5)))
    gradcheck(
        lambda x, w, b: (F.batch_norm(x, rm.copy(), rv.copy(), w, b, training=True) * proj).sum(),
        [t64(rng, 3, 4, 5), w, b],
    )


def test_batchnorm_gradcheck_2d_input(rng):
    proj = Tensor(rng.standard_normal((6, 3)))
    gradcheck(
        lambda x: (F.batch_norm(x, np.zeros(3), np.ones(3), training=True) * proj).sum(),
        [t64(rng, 6, 3)],
    )


def test_batchnorm_matches_torch_train_and_eval(rng):
    torch = pytest.importorskip("torch")
    x = rng.standard_normal((8, 4, 7)).astype(np.float32) * 3 + 1
    ours = nn.BatchNorm1d(4, momentum=0.1)
    ref = torch.nn.BatchNorm1d(4, momentum=0.1)
    ours.weight.data[:] = rng.standard_normal(4)
    ours.bias.data[:] = rng.standard_normal(4)
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(ours.weight.data))
        ref.bias.copy_(torch.from_numpy(ours.bias.data))
    for _ in range(3):  # running stats follow torch over several steps
        xt = Tensor(x, requires_grad=True)
        tx = torch.tensor(x, requires_grad=True)
        g = rng.standard_normal(x.shape).astype(np.float32)
        out = ours(xt)
        out.backward(g)
        tout = ref(tx)
        tout.backward(torch.from_numpy(g))
        np.testing.assert_allclose(out.data, tout.detach().numpy(), atol=1e-5)
        np.testing.assert_allclose(xt.grad, tx.grad.numpy(), atol=1e-4)
        np.testing.assert_allclose(ours.weight.grad, ref.weight.grad.numpy(), atol=1e-4)
        ours.zero_grad()
        ref.zero_grad()
        x = x * 0.5 + 2
    np.testing.assert_allclose(ours.running_mean.data, ref.running_mean.numpy(), atol=1e-5)
    np.testing.assert_allclose(ours.running_var.data, ref.running_var.numpy(), atol=1e-4)
    ours.eval()
    ref.eval()
    with no_grad():
        np.testing.assert_allclose(
            ours(Tensor(x)).data, ref(torch.from_numpy(x)).detach().numpy(), atol=1e-5
        )


def test_batchnorm_state_dict_includes_running_stats():
    bn = nn.BatchNorm1d(3)
    bn.running_mean.data[:] = [1, 2, 3]
    sd = bn.state_dict()
    assert set(sd) == {"weight", "bias", "running_mean", "running_var"}
    bn2 = nn.BatchNorm1d(3)
    bn2.load_state_dict(sd)
    assert bn2.running_mean.data.tolist() == [1, 2, 3]
    assert len(list(bn2.parameters())) == 2  # buffers are not trained


def test_dropout_train_and_eval(rng):
    d = nn.Dropout(0.25)
    x = Tensor(np.ones((200, 50), np.float32), requires_grad=True)
    y = d(x)
    kept = y.data != 0
    assert 0.7 < kept.mean() < 0.8
    np.testing.assert_allclose(y.data[kept], 1 / 0.75)  # inverted dropout keeps the mean
    y.sum().backward()
    np.testing.assert_allclose(x.grad, kept / 0.75)
    d.eval()
    assert d(x) is x


def test_global_avg_pool(rng):
    x = t64(rng, 2, 3, 5)
    out = nn.GlobalAvgPool1d()(x)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, x.data.mean(-1))
    gradcheck(lambda x: (nn.GlobalAvgPool1d()(x) ** 2).sum(), [x])


@pytest.mark.parametrize(("stride", "padding"), [(1, 1), (2, 0), (2, 2)])
def test_depthwise_fast_path_gradcheck(rng, stride, padding):
    w = t64(rng, 4, 1, 3)
    b = t64(rng, 4)
    proj = None

    def f(x, w, b):
        nonlocal proj
        out = F.conv1d(x, w, b, stride=stride, padding=padding, groups=4)
        if proj is None:
            proj = Tensor(rng.standard_normal(out.shape))
        return (out * proj).sum()

    gradcheck(f, [t64(rng, 2, 4, 9), w, b])


def test_depthwise_matches_torch(rng):
    torch = pytest.importorskip("torch")
    x = rng.standard_normal((2, 6, 11))
    w = rng.standard_normal((6, 1, 3))
    ours = F.conv1d(Tensor(x), Tensor(w), stride=2, padding=1, groups=6).data
    ref = torch.nn.functional.conv1d(
        torch.from_numpy(x), torch.from_numpy(w), stride=2, padding=1, groups=6
    )
    np.testing.assert_allclose(ours, ref.numpy(), atol=1e-12)
