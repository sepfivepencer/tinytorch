"""Stage 3: the C GEMM must match NumPy for every shape, variant and thread count."""

import numpy as np
import pytest

import tinytorch
import tinytorch.nn.functional as F
from tinytorch import Tensor, gemm

pytestmark = pytest.mark.skipif(not gemm.available(), reason="no C compiler")

# Shapes chosen to hit every edge: empty-ish, smaller than one micro-tile (6 x 16),
# not multiples of MR / NR / KC / MC, and bigger than one KC (256) and MC (72) block.
SHAPES = [
    (1, 1, 1),
    (1, 17, 3),
    (5, 7, 13),
    (6, 16, 8),
    (7, 33, 257),
    (73, 15, 300),
    (130, 257, 513),
    (64, 64, 64),
]


def _check(c, a, b):
    ref = a.astype(np.float64) @ b.astype(np.float64)
    tol = 1e-5 * max(1.0, np.sqrt(a.shape[1]))
    np.testing.assert_allclose(c, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("variant", ["naive", "blocked", "simd"])
@pytest.mark.parametrize(("m", "n", "k"), SHAPES)
def test_sgemm_matches_numpy(rng, variant, m, n, k):
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    c = gemm.sgemm(a, b, variant=variant, threads=1)
    assert c.shape == (m, n) and c.dtype == np.float32
    _check(c, a, b)


@pytest.mark.parametrize("threads", [2, 3, 4, 7, 64])
def test_sgemm_threads(rng, threads):
    a = rng.standard_normal((301, 200)).astype(np.float32)
    b = rng.standard_normal((200, 150)).astype(np.float32)
    _check(gemm.sgemm(a, b, threads=threads), a, b)


def test_sgemm_more_threads_than_rows(rng):
    a = rng.standard_normal((3, 400)).astype(np.float32)
    b = rng.standard_normal((400, 900)).astype(np.float32)
    _check(gemm.sgemm(a, b, threads=8), a, b)


def test_sgemm_non_contiguous_and_float64_inputs(rng):
    a = rng.standard_normal((50, 40)).T  # (40, 50), float64, transposed view
    b = rng.standard_normal((70, 50))[:, ::-1].T  # (50, 70), negative strides
    c = gemm.sgemm(a, b)
    _check(c, a.astype(np.float32), b.astype(np.float32))


def test_sgemm_zero_k_gives_zeros():
    c = gemm.sgemm(np.zeros((4, 0), np.float32), np.zeros((0, 5), np.float32))
    assert c.shape == (4, 5) and not c.any()


def test_sgemm_bad_shapes():
    with pytest.raises(ValueError):
        gemm.sgemm(np.zeros((2, 3), np.float32), np.zeros((4, 2), np.float32))
    with pytest.raises(ValueError):
        gemm.sgemm(np.zeros((2, 3), np.float32), np.zeros((3, 2), np.float32), variant="x")


@pytest.mark.parametrize(
    ("sa", "sb"),
    [
        ((4, 5), (5, 3)),
        ((5,), (5, 3)),
        ((4, 5), (5,)),
        ((5,), (5,)),
        ((2, 4, 5), (5, 3)),
        ((2, 4, 5), (2, 5, 3)),
        ((3, 1, 4, 5), (2, 5, 3)),
        ((2, 3, 4, 5), (1, 5, 3)),
    ],
)
def test_backend_matmul_matches_numpy(rng, sa, sb):
    a = rng.standard_normal(sa).astype(np.float32)
    b = rng.standard_normal(sb).astype(np.float32)
    with tinytorch.matmul_backend("c"):
        out = gemm.matmul(a, b)
    ref = a @ b
    assert np.shape(out) == ref.shape
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_backend_leaves_float64_on_numpy(rng):
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((4, 2))
    with tinytorch.matmul_backend("c"):
        np.testing.assert_array_equal(gemm.matmul(a, b), a @ b)


def test_backend_switch_restores():
    assert tinytorch.get_matmul_backend() == "numpy"
    with tinytorch.matmul_backend("c"):
        assert tinytorch.get_matmul_backend() == "c"
    assert tinytorch.get_matmul_backend() == "numpy"
    with pytest.raises(ValueError):
        tinytorch.set_matmul_backend("cuda")


def _grads(fn, *arrays):
    ts = [Tensor(x, requires_grad=True) for x in arrays]
    out = fn(*ts)
    out.backward(np.ones(out.shape, dtype=np.float32))
    return [out.data] + [t.grad for t in ts]


@pytest.mark.parametrize(("sa", "sb"), [((8, 20), (20, 6)), ((3, 8, 20), (20, 6))])
def test_tensor_matmul_forward_backward_on_c_backend(rng, sa, sb):
    a = rng.standard_normal(sa).astype(np.float32)
    b = rng.standard_normal(sb).astype(np.float32)
    ref = _grads(lambda x, y: x @ y, a, b)
    with tinytorch.matmul_backend("c"):
        got = _grads(lambda x, y: x @ y, a, b)
    for g, r in zip(got, ref, strict=True):
        np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("groups", [1, 4])
def test_conv1d_on_c_backend(rng, groups):
    x = rng.standard_normal((2, 8, 15)).astype(np.float32)
    w = rng.standard_normal((8, 8 // groups, 3)).astype(np.float32)
    fn = lambda xx, ww: F.conv1d(xx, ww, padding=1, groups=groups)  # noqa: E731
    ref = _grads(fn, x, w)
    with tinytorch.matmul_backend("c"):
        got = _grads(fn, x, w)
    for g, r in zip(got, ref, strict=True):
        np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)
