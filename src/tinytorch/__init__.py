"""TinyTorch: a tiny deep learning framework written from scratch."""

from . import data, gemm, nn, optim
from .autograd import is_grad_enabled, no_grad, unbroadcast
from .gemm import get_matmul_backend, matmul_backend, set_matmul_backend
from .gradcheck import gradcheck, numerical_grad
from .tensor import Tensor

__all__ = [
    "Tensor",
    "data",
    "gemm",
    "get_matmul_backend",
    "matmul_backend",
    "set_matmul_backend",
    "nn",
    "optim",
    "gradcheck",
    "is_grad_enabled",
    "no_grad",
    "numerical_grad",
    "unbroadcast",
]
__version__ = "0.1.0"
