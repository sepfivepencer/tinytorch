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
    data: np.ndarray  # float64 in stage 1 (needed for gradcheck); float32 from stage 2
    grad: np.ndarray | None  # same shape as data, filled by backward()
    requires_grad: bool
    _parents: tuple[Tensor, ...]  # inputs that produced this tensor (empty for leaves)
    # (only recorded when some parent requires grad)
    _backward: Callable[[], None]  # pushes self.grad into each parent's .grad
    _op: str  # "add", "matmul", ... for debugging / graph printing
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

---

## Stage 2: Layers + optimizers

### Concepts in one paragraph each

**Module and Parameter.** A `Parameter` is a Tensor that a layer owns and wants trained.
A `Module` finds its Parameters (and child Modules) by scanning its attributes, so
`model.parameters()` walks the whole tree. This is how an optimizer gets "every weight in
the network" without you listing them.

**Weight initialisation.** If weights are too big, activations explode layer by layer;
too small, they vanish. Sampling from `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` (PyTorch's
default) keeps the output variance of each layer roughly equal to its input variance.

**Softmax and its Jacobian.** `s = softmax(x)` has Jacobian `diag(s) - s sᵀ`. Its VJP is
`s * (g - <g, s>)`: one dot product, no n×n matrix.

**Cross-entropy, fused.** `loss = -log softmax(x)[y]`. Combining softmax and log lets us
use `log_softmax = x - logsumexp(x)` (stable, no `log(0)`), and the gradient simplifies
to `(softmax(x) - one_hot(y)) / N`. That one line is the gradient behind every classifier.

**im2col.** A 1-D convolution slides a kernel of width K over the input. im2col copies
every window into a row of a matrix, shape (N, L_out, C·K). Then convolution is *one*
matrix multiply with the kernels reshaped to (C·K, C_out). Cost: K× more memory. Benefit:
all the work lands in GEMM, which stage 3 makes fast. The backward of im2col is
**col2im**, which scatter-adds each window's gradient back to the positions it came from
(overlapping windows add up). A test checks they are adjoint: `<im2col(x), c> = <x, col2im(c)>`.

**Groups and depthwise convolution.** `groups=G` splits channels into G independent
blocks. With `groups = C`, each channel gets its own filter (depthwise). Depthwise
followed by a 1×1 (pointwise) conv is the "depthwise separable" block of the stage 4
DS-CNN, using roughly K× fewer multiplies than a full conv.

**SGD with momentum.** `v = μv + g; p -= lr·v`. Momentum averages gradients over steps,
so noise cancels and consistent directions speed up.

**Adam.** Keeps running averages of `g` (m) and `g²` (v), divides `m` by `sqrt(v)`, so
each parameter gets its own step size. The `1 - βᵗ` terms correct the bias from starting
m and v at zero.

### Design

```
src/tinytorch/
├── nn/
│   ├── module.py       # Module, Parameter, state_dict, train/eval
│   ├── layers.py       # Linear, Conv1d, ReLU, Softmax, Flatten, Sequential, manual_seed
│   └── functional.py   # softmax, log_softmax, cross_entropy, im2col1d, col2im1d, conv1d
├── optim.py            # Optimizer, SGD, Adam (update rules identical to torch.optim)
└── data.py             # MNIST download + cache, mini-batch iterator
examples/train_mnist.py # TinyTorch vs PyTorch on identical init + identical batches
```

Key decisions:

1. **float32 by default.** Python numbers, lists and int arrays become float32. NumPy
   float arrays keep their dtype, so gradcheck still runs in float64. A Python scalar in an
   op takes the tensor's dtype, so `x * 2.0` never silently upcasts.
2. **Shapes and init mirror PyTorch** (`Linear.weight` is `(out, in)`, `Conv1d.weight` is
   `(C_out, C_in/groups, K)`), so `state_dict` copies straight into a torch model. The
   MNIST comparison starts both frameworks from the same weights.
3. **softmax, log_softmax and cross_entropy are fused ops** with hand-written VJPs, not
   compositions. Faster, numerically stable, and they are the lesson.
4. **conv1d is composed from autograd ops** (`im2col` op + reshape/transpose + batched
   matmul + bias add). Only `im2col` needs a hand-written backward (`col2im`); everything
   else reuses stage 1. Groups become the batch dimension of the matmul.
5. **Optimizers own their state** (velocity, m, v, step count) in lists indexed like
   `params`, and skip parameters whose `.grad` is None.

### Testing

- Gradchecks (float64) for softmax, log_softmax, cross_entropy and conv1d across
  stride / padding / groups, plus an im2col/col2im adjointness test.
- PyTorch parity: Linear and Conv1d forward + all grads, cross-entropy loss + grad to 1e-10.
- SGD (plain, momentum, weight decay) and Adam (default, weight decay, custom betas)
  follow PyTorch's parameter trajectory for 20 steps to 1e-10.
- `examples/train_mnist.py` trains an MLP and a small depthwise-separable 1-D CNN in both
  frameworks from identical weights and identical batches.

### Results (5 epochs, Adam lr 1e-3, batch 128, identical init and batches)

| model | params | TinyTorch test acc | PyTorch test acc | TinyTorch s/epoch | PyTorch s/epoch (1 thread) |
|---|---|---|---|---|---|
| MLP 784-128-10 | 101,770 | 96.92% | 96.91% | 0.9 | 0.7 |
| DS-CNN-1D (rows as channels) | 38,890 | 96.98% | 96.91% | 7.8 | 2.2 |

The loss curves lie on top of each other (`docs/img/mnist_curves.png`). The CNN is ~3.5×
slower than PyTorch: im2col copies plus NumPy's batched matmul over small group blocks.
That gap is the motivation for stage 3's C GEMM. Measured on the dev container CPU; rerun
`python examples/train_mnist.py` to reproduce (numbers go to `docs/results/mnist.json`).
