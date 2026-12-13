import numpy as np
import pytest

from tinytorch import Tensor


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def randt(rng):
    """Make a random float64 leaf tensor that requires grad."""

    def make(*shape, positive=False):
        x = rng.standard_normal(shape)
        if positive:
            x = np.abs(x) + 0.5
        return Tensor(x, requires_grad=True)

    return make
