"""PCA via the singular value decomposition (stage 4, for visualising features).

For a centred data matrix X (n samples x d features), the SVD X = U S V^T gives:
- the rows of V^T: orthonormal directions of decreasing variance (principal axes),
- S^2 / (n - 1): the variance along each axis (the eigenvalues of the covariance),
- X V = U S: the coordinates of every sample in that new basis.

Using the SVD of X directly (instead of eigendecomposing X^T X) avoids squaring the
condition number, so small-variance directions stay accurate.
"""

from __future__ import annotations

import numpy as np


class PCA:
    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, x: np.ndarray) -> PCA:
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        # SVD signs are arbitrary; make the largest |entry| of each axis positive so plots
        # do not flip between runs.
        signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(axis=1)])
        vt = vt * signs[:, None]
        var = s**2 / (len(x) - 1)
        k = self.n_components
        self.components = vt[:k]
        self.explained_variance = var[:k]
        self.explained_variance_ratio = var[:k] / var.sum()
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.components.T

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z @ self.components + self.mean
