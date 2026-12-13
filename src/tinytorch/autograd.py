"""Autograd machinery that is independent of any single op.

- `no_grad` / `is_grad_enabled`: switch graph recording off for inference.
- `unbroadcast`: reverse NumPy broadcasting in a backward pass.
- `topological_order`: order the graph so each node runs after all its consumers.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .tensor import Tensor

_grad_enabled = True


def is_grad_enabled() -> bool:
    return _grad_enabled


@contextmanager
def no_grad() -> Iterator[None]:
    """Inside this block, ops build no graph (faster, less memory). Restores on exit."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum `grad` down to `shape`.

    If an input of shape (3,) was broadcast to (4, 3), each of its elements was used 4
    times, so its gradient is the sum of the 4 copies' gradients.
    """
    # 1. NumPy adds new axes on the left: sum them away.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2. Axes that were size 1 and got stretched: sum them, keeping the size-1 axis.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def topological_order(root: Tensor) -> list[Tensor]:
    """Return every node reachable from `root` that requires grad, parents first.

    Iterative post-order DFS: a node is appended only after all of its parents, so the
    reversed list visits each node only after every node that consumes it. Using an
    explicit stack (not recursion) keeps 100k-node graphs safe from RecursionError.
    """
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))  # revisit after its parents are finished
        for parent in node._parents:
            if parent.requires_grad and id(parent) not in visited:
                stack.append((parent, False))
    return order
