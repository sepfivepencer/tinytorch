"""Dataset helpers: MNIST download/caching and a minimal mini-batch iterator."""

from __future__ import annotations

import gzip
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_mnist(root: str | Path = "data/mnist"):
    """Return (x_train, y_train, x_test, y_test). Images are float32 in [0, 1], (N, 28, 28)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in MNIST_FILES.items():
        path = root / name
        if not path.exists():
            urllib.request.urlretrieve(MNIST_URL + name, path)
        out[key] = _read_idx(path)
    x_train = out["x_train"].astype(np.float32) / 255.0
    x_test = out["x_test"].astype(np.float32) / 255.0
    return x_train, out["y_train"].astype(np.int64), x_test, out["y_test"].astype(np.int64)


def batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(len(x))
    if shuffle:
        (rng or np.random.default_rng()).shuffle(idx)
    for start in range(0, len(x), batch_size):
        b = idx[start : start + batch_size]
        yield x[b], y[b]
