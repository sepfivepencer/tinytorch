# TinyTorch design notes

Living document. Each stage adds a section. Status: **Stage 1 implemented, awaiting review.**

---

## Stage 1: Tensor + autograd

### Goal

A `Tensor` class that wraps a NumPy array, records every operation applied to it as a
graph, and can compute the gradient of a scalar result with respect to every input by
calling `.backward()`. Every op must pass a numerical gradient check.

### Concepts in one paragraph each

**Computation graph.** Every time you compute `c = a * b`, we build a node `c` that
remembers its parents (`a`, `b`) and a small function that knows how to push a gradient
from `c` back to `a` and `b`. A full forward pass builds a DAG (directed acyclic graph)
whose leaves are inputs/weights and whose root is the loss.

**Chain rule.** If `L` depends on `x` only through `y`, then `dL/dx = dL/dy * dy/dx`.
Backprop is the chain rule applied node by node, starting at the loss with `dL/dL = 1`.
When a value is used twice (`y = x * x`), its gradient is the *sum* of the gradients
from each use. That is why we accumulate with `+=`.

**Jacobian and vector-Jacobian product (VJP).** For `y = f(x)` with `x` in R^n and `y` in
R^m, the Jacobian `J` is the m x n matrix of all partials `dy_i/dx_j`. We never build it
(for a 1000x1000 matmul it would have 10^12 entries). Backprop only needs
`grad_x = grad_y @ J`, the VJP: "given how much L cares about each output, how much does
it care about each input?" Each op implements its VJP directly in closed form.
Examples:

| op | forward | VJP (`g` = upstream grad) |
|---|---|---|
| add | `a + b` | `g`, `g` |
| mul | `a * b` | `g * b`, `g * a` |
| matmul | `A @ B` | `g @ B.T`, `A.T @ g` |
| sum | `x.sum()` | `g` broadcast back to `x.shape` |
| exp | `exp(x)` | `g * exp(x)` |
| log | `log(x)` | `g / x` |

**Topological sort.** We must not run a node's backward until *all* of its consumers have
added their gradient to it. A topological order (every node after its parents) reversed
guarantees that. We get it with a depth-first search from the loss.

**Broadcasting in reverse.** If `a` has shape `(3,)` and is added to `b` of shape
`(4, 3)`, NumPy silently copies `a` 4 times. In the backward pass the 4 copies each
receive a gradient, so `a.grad` is the sum over that copied axis. A helper
`unbroadcast(grad, shape)` sums out the extra axes.

**Numerical gradient check.** For any scalar function `f`, the central difference
`(f(x + eps) - f(x - eps)) / (2 * eps)` approximates `df/dx` with error O(eps^2).
We perturb each input element one at a time in float64 with `eps = 1e-6` and compare to
autograd with `rtol = 1e-5, atol = 1e-7`. This is the ground truth for every op.

### Repo layout

```
tinytorch/
├── src/tinytorch/
│   ├── __init__.py          # public API: Tensor, no_grad, gradcheck
│   ├── tensor.py            # Tensor class, ops and their VJPs, backward driver
│   ├── autograd.py          # topo sort, no_grad, unbroadcast
│   ├── gradcheck.py         # numerical gradient checker
│   ├── nn/                  # stage 2: Module, Linear, Conv1d, losses
│   ├── optim/               # stage 2: SGD, Adam
│   ├── audio/               # stage 4: FFT, mel, MFCC
│   └── quant/               # stage 5: int8 quantization, WakeChip export
├── csrc/                    # stage 3: blocked GEMM in C (SIMD + threads)
├── tests/
│   ├── test_tensor_basics.py   # construction, shapes, dtype, repr
│   ├── test_backward.py        # graph traversal, accumulation, reuse, no_grad
│   ├── test_gradcheck_ops.py   # every op through gradcheck (parametrized)
│   └── test_vs_torch.py        # same graph in PyTorch, compare grads (skipped if torch missing)
├── benchmarks/              # stage 3
├── notebooks/               # reproducible walkthrough notebook
├── docs/design.md           # this file
├── .github/workflows/ci.yml # ruff + pytest on push/PR
├── pyproject.toml           # src layout, deps, ruff + pytest config
├── LICENSE                  # MIT
└── README.md
```

Why a `src/` layout: tests import the installed package (`pip install -e .`), so we catch
packaging mistakes early and never accidentally import from the repo root.

### Tensor design

```python
class Tensor:
    data: np.ndarray          # float64 in stage 1 (needed for gradcheck); float32 from stage 2
    grad: np.ndarray | None   # same shape as data, filled by backward()
    requires_grad: bool
    _parents: tuple[Tensor, ...]   # inputs that produced this tensor (empty for leaves)
                                   # (only recorded when some parent requires grad)
    _backward: Callable[[], None]  # pushes self.grad into each parent's .grad
    _op: str                       # "add", "matmul", ... for debugging / graph printing
```

Key decisions:

1. **Closure per op, not an `Op` class hierarchy.** Each op builds the output tensor and
   attaches a `_backward` closure that captures the inputs. It is short and easy to read.
   (Trade-off: harder to serialize the graph. We do not need that.)
2. **Gradients are plain `np.ndarray`, not Tensors.** So no higher-order gradients. That
   keeps stage 1 small; we can revisit if we ever need double-backward.
3. **`requires_grad` propagates.** An output requires grad if any parent does. If none do
   (or inside `no_grad()`), we skip storing parents and the closure, so inference builds
   no graph.
4. **Gradients accumulate** (`+=`) like PyTorch. Optimizers call `zero_grad()` in stage 2.
5. **`backward()`** only on a scalar unless you pass an explicit `grad` of the same shape.
   It does: topo sort (iterative DFS, so deep graphs do not hit Python's recursion limit),
   set `self.grad = ones`, then call `_backward` on nodes in reverse topo order.
6. **Broadcasting** is handled once, in `unbroadcast`, called by every binary op's VJP.
7. **Operator overloading**: `+ - * / ** @`, unary `-`, and reversed versions (`2 * t`).

### Stage 1 op list

Elementwise: `add, sub, mul, div, neg, pow (scalar exponent), exp, log, tanh, relu`
Linear algebra: `matmul` (2-D first, batched later if needed), `transpose`
Reductions: `sum(axis=None, keepdims=False)`, `mean`, `max` (gradient goes to the argmax)
Shape: `reshape`, indexing `t[idx]` (gradient scattered back with `np.add.at`)

### Testing strategy (tests first)

- Every op is parametrized into `test_gradcheck_ops.py` with random float64 inputs,
  including broadcast shapes.
- Graph tests: a node used twice, a diamond graph, a 10,000-node chain (no recursion
  error), `no_grad` builds no graph, `backward()` twice accumulates.
- `test_vs_torch.py` builds a tiny 2-layer MLP loss in both frameworks and compares
  every gradient to 1e-10. PyTorch is only a test dependency.

### Implementation notes (what changed from the proposal)

- `matmul` handles 1-D and batched operands. Its VJP promotes vectors to matrices the
  same way `np.matmul` does, applies `dA = G Bᵀ`, `dB = Aᵀ G`, then unbroadcasts and
  reshapes back. One formula covers vec@mat, mat@vec, dot, mat@mat and batched.
- `max` splits the gradient evenly between tied maxima (same as `torch.amax`).
- `__getitem__` scatters the gradient with `np.add.at`, so repeated fancy indices
  accumulate instead of overwriting.
- `backward()` frees the `.grad` of intermediate nodes after use (only leaves keep
  `.grad`, like PyTorch), which matters for memory once networks get big.
- `__array_priority__` is set so `ndarray * Tensor` returns a Tensor instead of NumPy
  looping over the Tensor as an object.
- `mean` is `sum / n`, so it needs no VJP of its own.

### Decisions

- Default dtype is float64 in stage 1 (needed for gradcheck). Stage 2 switches the
  default to float32 for speed; gradcheck keeps forcing float64.
- `__getitem__` landed in stage 1 (needed for cross-entropy target picking in stage 2).

### Results

- 76 tests: 43 op gradchecks (incl. broadcast, batched matmul, fancy indexing),
  graph tests (reuse, diamond, 20,000-node chain, no_grad), a composite MLP +
  log-softmax loss gradcheck, and a PyTorch comparison (max error under 1e-10).
