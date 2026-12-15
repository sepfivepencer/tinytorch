"""Stage 4: PCA via SVD."""

import numpy as np
import pytest

from tinytorch import linalg


@pytest.fixture
def data(rng):
    # 500 points stretched along known directions: variances 9, 4, 0.25, 0.01
    z = rng.standard_normal((500, 4)) * np.array([3.0, 2.0, 0.5, 0.1])
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    return z @ q.T + np.array([5.0, -2.0, 0.0, 1.0]), q


def test_pca_matches_covariance_eigendecomposition(data):
    x, _ = data
    pca = linalg.PCA(2).fit(x)
    cov = np.cov(x, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    np.testing.assert_allclose(pca.explained_variance, evals[order][:2], rtol=1e-10)
    for i in range(2):  # same axis up to sign
        assert abs(abs(pca.components[i] @ evecs[:, order[i]]) - 1) < 1e-10


def test_pca_components_orthonormal_and_recover_true_axes(data):
    x, q = data
    pca = linalg.PCA(4).fit(x)
    np.testing.assert_allclose(pca.components @ pca.components.T, np.eye(4), atol=1e-12)
    assert abs(pca.components[0] @ q[:, 0]) > 0.99
    np.testing.assert_allclose(pca.explained_variance_ratio.sum(), 1.0)


def test_pca_transform_and_inverse(data):
    x, _ = data
    pca = linalg.PCA(4).fit(x)
    z = pca.transform(x)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-10)  # centred
    np.testing.assert_allclose(pca.inverse_transform(z), x, atol=1e-10)  # all comps: exact
    z2 = linalg.PCA(2).fit(x).transform(x)
    np.testing.assert_allclose(z2, z[:, :2] * np.sign(z[:1, :2] * z2[:1]), atol=1e-10)


def test_pca_sign_is_deterministic(data):
    x, _ = data
    c = linalg.PCA(2).fit(x).components
    assert (c[np.arange(2), np.abs(c).argmax(axis=1)] > 0).all()
