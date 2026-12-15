# TinyTorch design notes

Living document. Each stage adds a section. Status: **Stages 1-5 implemented.**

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

---

## Stage 3: Performance (C GEMM)

### Concepts in one paragraph each

**Why GEMM matters.** Linear layers are a matmul, and im2col turns convolution into one
too. Nearly all training FLOPs land in `C = A @ B` (GEMM, "general matrix multiply").
An `n x n` GEMM does `2n³` FLOPs but touches only `3n²` numbers, so in principle each
number can be reused `n` times. A fast GEMM is all about actually getting that reuse.

**Memory hierarchy and cache locality.** A core can do dozens of multiply-adds in the
time one value arrives from RAM. Caches (L1 ~32-48 KB, L2 ~1-2 MB, L3 shared) are small
and fast, and data moves in 64-byte lines. *Spatial locality*: use every float in a line
you fetched. *Temporal locality*: reuse a value while it is still in cache. The naive
`i-j-k` loop walks `B` down a column, so every inner step hits a new cache line, and for
large `n` nothing stays in cache between reuses (the chart shows it falling to 0.2
GFLOPS at n=1024).

**Blocking (tiling).** Cut the matrices into blocks that fit each cache level and finish
all the work on a block before moving on. We use the Goto/BLIS loop nest: a `KC x NC`
panel of `B` (L3), an `MC x KC` block of `A` (L2), a `KC x NR` sliver of `B` (L1), and an
`MR x NR` tile of `C` that lives in **registers** for the whole `KC` loop.

**Packing.** Before using a block we copy it into a contiguous buffer in exactly the
order the micro-kernel reads it (A in `MR`-row slivers, B in `NR`-column slivers,
zero-padded at the edges). Copying costs `O(n²)` but makes the `O(n³)` part read memory
strictly sequentially, and the zero padding removes all bounds checks from the hot loop.

**SIMD.** One instruction operates on a vector of floats: 8 with AVX2, 16 with AVX-512,
4 with ARM NEON. A fused multiply-add (FMA) does `c += a * b` on a whole vector. Our
micro-kernel holds a `6 x 2-vector` tile of C in 12 registers; each step loads 2 vectors
of B, broadcasts 6 scalars of A and issues 12 FMAs. That ratio (12 FMAs per 8 loads) is
what makes it compute bound. We write it with GCC/Clang *vector extensions*
(`float __attribute__((vector_size(...)))`), so the same C compiles to AVX-512, AVX2 or
NEON (Apple silicon) with no intrinsics.

**Threads.** Each thread takes a horizontal stripe of `C` (a range of rows of `A`) and
packs its own `A` blocks; the packed `B` panel is shared read-only. No locks are needed
because no two threads write the same element of `C`. Threads are created with pthreads
per `B` panel; for small problems we cap threads so each gets at least ~8 MFLOP.

### Design

```
src/tinytorch/csrc/gemm.c   naive, blocked (scalar kernel), blocked + SIMD + pthreads
src/tinytorch/_clib.py      compile csrc/*.c with the system cc on first use, cache, ctypes
src/tinytorch/gemm.py       sgemm(a, b, variant, threads), matmul(), set_matmul_backend()
examples/bench_gemm.py      GFLOPS ladder vs NumPy -> docs/img/gemm_gflops.png
```

Key decisions:

1. **ctypes + compile-on-first-use** instead of pybind11 or a setuptools extension. The
   package stays pure Python to install; `_clib.load("gemm")` runs `cc -O3 -march=native
   -shared` once and caches the `.so` under `~/.cache/tinytorch`, keyed by a hash of the
   source and flags (editing the C file triggers a rebuild). `-march=native` lets the
   compiler use AVX-512/AVX2/NEON; if that flag fails, it retries `-mcpu=native`, then no
   arch flag. No compiler means the C backend is unavailable and NumPy is used.
2. **Backend switch, NumPy by default.** `tinytorch.set_matmul_backend("c")` (or the
   `matmul_backend("c")` context manager) routes every float32 `Tensor @` (forward and
   backward, so also `Linear` and `conv1d`) to the C GEMM. float64 (gradcheck) always
   stays on NumPy. The default stays NumPy because OpenBLAS is still faster multi-threaded.
3. **Batched matmul**: if `B` has no real batch dimension, the batch of `A` is folded into
   rows (one big GEMM, which is how conv1d with `groups=1` runs); otherwise loop over the
   batch.
4. **Vector width is a compile-time choice** (16 floats with AVX-512, else 8), so the
   micro-tile is 6x32 or 6x16 and always uses 12 accumulators.
5. The scalar blocked kernel disables auto-vectorisation explicitly, so the chart
   separates what blocking buys from what SIMD buys.

### Testing

- `tests/test_gemm.py`: every variant against float64 NumPy on shapes that hit every
  edge case (1x1x1, smaller than a micro-tile, not multiples of MR/NR/KC/MC, bigger than
  one block), 2-64 threads (including more threads than rows), transposed and negative-
  stride inputs, K = 0.
- The backend path of `matmul` against `np.matmul` for 1-D, 2-D and broadcast batched
  shapes; Tensor matmul and conv1d forward + backward identical on both backends.
- Skipped automatically when no C compiler exists.

### Results (`python examples/bench_gemm.py`, Intel Xeon @ 2.1 GHz, AVX-512, 4 vCPUs)

| n | naive C | blocked scalar | SIMD 1 thread | SIMD 4 threads | NumPy 1 thread | NumPy 4 threads |
|---|---|---|---|---|---|---|
| 256 | 1.9 | 2.9 | 70.5 | 65.7 | 84.1 | 256.5 |
| 512 | 2.1 | 5.1 | 105.7 | 166.3 | 115.8 | 306.2 |
| 1024 | 0.2 | 5.2 | 106.1 | 241.2 | 108.7 | 337.0 |
| 2048 | - | - | 84.5 | 232.4 | 88.8 | 345.4 |

(GFLOPS, best of several runs.) Single-threaded, the SIMD kernel reaches **95-98% of
OpenBLAS** from n = 512 up and is **~500x the naive loop** at n = 1024. With 4 threads it
reaches 70% of multi-threaded OpenBLAS: the 4 vCPUs are 2 physical cores with
hyper-threading, and OpenBLAS also parallelises the B packing and uses hand-tuned
assembly with prefetching. Small matrices (n = 64) are slow for us because each call pays
ctypes overhead and allocates packing buffers.

![GFLOPS](img/gemm_gflops.png)

Ideas not done (and why): prefetch instructions and assembly micro-kernels (diminishing
returns for the lesson), a persistent thread pool (thread start is ~20 µs, which only
matters for small matrices), parallel B packing.

---

## Stage 4: Wake-word model

### Concepts in one paragraph each

**Fourier transform and the FFT.** The DFT writes a signal of N samples as a sum of N
sinusoids: `X = F x` with `F[k, n] = exp(-2πi kn / N)`. As a matrix-vector product that
costs N². The Cooley-Tukey FFT notices that the DFT of N points is two DFTs of N/2
points (even and odd samples) glued together with "twiddle factors" `w^k`:
`X[k] = E[k] + w^k O[k]`, `X[k + N/2] = E[k] - w^k O[k]`. Repeating that log₂N times gives
O(N log N): for N = 512 that is ~4,600 butterflies instead of 262,144 multiply-adds. In
matrix language, F factors into log₂N sparse matrices times a permutation (bit reversal).

**Spectrogram.** Speech changes every few tens of milliseconds, so we cut the audio into
overlapping 32 ms frames (hop 20 ms), multiply each by a Hann window (so the frame edges
do not create fake high frequencies), FFT each frame and keep the power `|X|²`. One second
becomes a 49 x 257 time-frequency image.

**Mel filterbank.** Humans hear pitch roughly logarithmically: 100 to 200 Hz sounds as big
a step as 1000 to 2000 Hz. The mel scale `m = 2595 log10(1 + f/700)` captures that.
40 triangular filters, evenly spaced in mel, form a 40 x 257 matrix; one matmul turns the
spectrum into 40 perceptual band energies. Then a log, because loudness perception is
logarithmic too (and it turns a volume change into an additive offset).

**MFCC = DCT of log-mel.** Neighbouring mel bands are highly correlated. The DCT-II is an
orthonormal basis of cosines; projecting the 40 log-mel values onto it and keeping the
first 20 coefficients decorrelates and compresses them (the DCT is close to the PCA basis
for this kind of smooth, correlated data). Output: 20 x 49 per second of audio.

**Depthwise-separable CNN (DS-CNN).** A regular conv with C_in = C_out = 64 and kernel 3
has 64·64·3 = 12,288 weights. Splitting it into a depthwise conv (one 3-tap filter per
channel: 192 weights, mixes time) and a pointwise 1x1 conv (64·64 = 4,096 weights, mixes
channels) costs 4,288: ~3x fewer weights and multiplies for a similar receptive field.
That is why DS-CNNs dominate tiny on-device keyword spotting (Zhang et al., "Hello
Edge", 2017).

**Batch normalisation.** Normalises each channel to zero mean / unit variance over the
batch, then applies a learned scale γ and shift β. It makes training much less sensitive
to the learning rate. At inference it uses running averages, so it is a fixed per-channel
affine map, which stage 5 folds into the conv weights for free.

**PCA via SVD.** For a centred data matrix X = U S Vᵀ, the rows of Vᵀ are the
directions of largest variance and `S²/(n-1)` the variances. Projecting onto the first two
gives the best 2-D linear view of high-dimensional data (it keeps the most variance).
We use it to compare the raw MFCCs (980-D) with the network's 64-D embedding.

### Design

```
src/tinytorch/audio.py    fft, ifft, rfft (packed real trick), hann, frame,
                          power_spectrogram, hz_to_mel, mel_filterbank, dct_matrix, mfcc,
                          read_wav / write_wav (16-bit PCM via the stdlib wave module)
src/tinytorch/nn/         + BatchNorm1d (fused VJP, running stats as Buffers),
                          Dropout, GlobalAvgPool1d, depthwise fast path in conv1d
src/tinytorch/kws.py      Speech Commands splits, silence/unknown balancing,
                          augmentation, Normalizer, ds_cnn(), KWSModel (save/load),
                          StreamingDetector
src/tinytorch/linalg.py   PCA via SVD
examples/train_kws.py     data prep + cached features, training, PyTorch twin, plots
examples/pca_features.py  2-D PCA of MFCCs vs learned embedding
examples/wakeword_demo.py live microphone / WAV / synthetic stream demo, GIF renderer
```

Key decisions:

1. **Task: the standard 12-class Speech Commands v0.02 benchmark** (yes, no, up, down,
   left, right, on, off, stop, go, plus silence and unknown, each ~10% of a split, the
   TensorFlow recipe). It makes the accuracy comparable with published numbers, and any
   of the 10 keywords can act as the wake word (`--wake`). The unknown class is what stops
   other speech from triggering.
2. **1-D DS-CNN over time.** MFCC coefficients are channels and the 49 frames are the
   sequence, so the stage 2 `Conv1d` (with `groups` for depthwise) is all we need. A
   strided 5-tap conv (20 -> 64 channels, 49 -> 25 frames), 4 depthwise-separable blocks
   with BatchNorm + ReLU, global average pooling and one Linear layer: 25,484 parameters.
3. **FFT speed.** A pure radix-2 FFT over 2 million frames took 4 s per 1,000 clips. Two
   changes made it 3x faster without changing the algorithm's idea: the first 4 butterfly
   stages are done at once as a 16x16 DFT matmul (BLAS), and the real FFT packs even/odd
   samples into one half-length complex FFT. The MFCC path runs in complex64.
4. **Augmentation is precomputed**: the train set is stored clean plus 3 augmented copies
   (random ±100 ms shift, background noise at a random volume); each epoch every clip
   uses a random copy. Computing MFCCs on the fly would have cost ~60 s per epoch.
5. **Normalisation** is per MFCC coefficient, fitted on the train set and saved with the
   model (and later exported to WakeChip, whose DSP has to apply it).
6. **Streaming**: every 100 ms the last 1 s window is classified, probabilities are
   averaged over 3 windows, a keyword fires above 0.7, then is muted for 1 s.
7. **BatchNorm's backward is fused** (one closed-form VJP) rather than composed from
   ~10 autograd ops: it is the hottest op in training.

### Testing

- `tests/test_audio.py`: FFT/IFFT/real FFT against `np.fft` for N = 1..1024 and batched
  input, Parseval, Hann window, framing, a 1 kHz sine lands in FFT bin 32, mel scale
  round trip, filterbank triangles overlap and sum to 1, DCT orthonormal and equal to
  `scipy.fft.dct(norm="ortho")`, full MFCC equal to the same pipeline built from
  `np.fft` + SciPy, WAV round trip.
- `tests/test_nn_kws.py`: BatchNorm1d gradcheck (train mode, 2-D and 3-D) and PyTorch parity
  of output, input/weight grads and running statistics over 3 steps; buffers in
  `state_dict`; inverted dropout; pooling; depthwise fast path gradcheck + PyTorch.
- `tests/test_kws.py`: split/label logic and silence/unknown balancing on a tiny fake
  dataset, augmentation, model size, normaliser, save/load round trip, and the streaming
  detector (fires once per word with odd chunk sizes, respects `--wake`).
- `tests/test_linalg.py`: PCA equals the covariance eigendecomposition, recovers known
  axes, inverse transform, deterministic signs.

### Results (`python examples/train_kws.py --epochs 40 --torch`)

Speech Commands v0.02, 12 classes: 38,461 train / 4,629 validation / 5,092 test clips.
Adam, lr 3e-3 with cosine decay, batch 128, 40 epochs; both frameworks start from the same
weights and see the same mini-batches.

| model | params | TinyTorch test acc | PyTorch test acc |
|---|---|---|---|
| 1-D DS-CNN, 20 MFCC x 49 frames | 25,484 | **95.21%** | 94.89% |

Loss curves overlap (`docs/img/kws_curves.png`); the 0.3 point gap is within run-to-run
noise (dropout masks differ). One epoch takes ~49 s on the container CPU for both
frameworks together. Published DS-CNN-S with 2-D convs and 38.6k parameters reports
94.4% on v0.01 (Zhang et al. 2017), so a 25k-parameter 1-D model at 95% is in the right
range. Most confusions are the expected ones: "no"/"go", "off"/"up", and keywords vs
"unknown" (`docs/img/kws_confusion.png`).

PCA (`docs/img/kws_pca.png`): on raw MFCCs the first two components explain only 6% and
3% of the variance and the classes overlap completely, except silence. On the 64-D
embedding before the classifier they explain 16% and 15%, and "yes", "no" and silence
form separate clusters: the network has learned a space where the classes are linearly
separable, which is exactly what the final Linear layer needs.

Streaming demo (`docs/img/demo.gif`, built from test-set clips in background noise):
all 5 keywords detected, the 2 unknown words ignored, firing 0.4-0.9 s after each word
starts (the 3-window smoothing adds ~0.2 s).

![training curves](img/kws_curves.png)
![PCA](img/kws_pca.png)

---

## Stage 5: Quantization + export for WakeChip

### Concepts in one paragraph each

**Affine quantization.** Map a real range [lo, hi] onto the 256 integers of int8 with
`real = scale · (q - zero_point)`. `scale` is the step size; `zero_point` is the integer
that means real 0. We always widen the range to include 0, so 0 is exact: zero padding
and ReLU then cost nothing. Rounding error per value is at most `scale / 2`.

**Symmetric per-channel weights.** Weights get `zero_point = 0` (so the inner loop is a
plain `x · w` multiply-add) and one scale per output channel. Per-channel matters after
BatchNorm folding: γ/σ can differ 100x between channels, and a single scale for the whole
tensor would round the small channels to almost nothing.

**Integer-only inference.** With x and w quantized, a conv output is
`y = s_x s_w Σ (x_q - zp_x) w_q + b`. The sum runs entirely in integers (int8 x int8
products, int32 accumulator), and the bias is pre-quantized to int32 with scale
`s_x s_w`. The only real number left is the rescale `M = s_x s_w / s_y`, applied once per
output. Hardware has no floats, so M becomes a fixed-point pair: `M ≈ m0 · 2^-shift` with
m0 a 31-bit integer, computed as `(acc · m0 + 2^(shift-1)) >> shift` in 64-bit integers.

**Calibration.** Activations need ranges too, but they depend on the input. We run the
float model on 1,000 training clips and record each layer's range: either the min/max,
or the 0.01 / 99.99 percentiles, which ignores a handful of extreme values so the 256
levels are not wasted on them.

**BatchNorm folding.** In eval mode BN is `γ (x - μ)/σ + β` per channel: an affine map,
so it can be absorbed into the conv before it: `w' = w γ/σ`, `b' = (b - μ) γ/σ + β`. One
layer fewer, and the quantizer sees the weights that are actually used.

**SQNR.** Signal-to-quantization-noise ratio, `10 log10(Σx² / Σ(x - x̂)²)` in dB. Each
bit of precision is worth ~6 dB; a well-used int8 range gives ~40 dB. Measuring it per
layer shows where the error comes from and how it accumulates through the network.

### Design

```
src/tinytorch/quant.py       fold (BN folding), float_forward, calibrate, choose_qparams,
                             quantize_weights, quantize_multiplier, requantize, sqnr_db,
                             quantize -> QModel (integer-only run())
src/tinytorch/wakechip.py    .wkch writer / reader (format spec in its docstring), C runner
src/tinytorch/csrc/wakechip.c  reference runtime in C99: no floats, no malloc
examples/quantize_kws.py     accuracy of every variant, bit sweep, per-layer SQNR, export
```

Key decisions:

1. **Integer-only, not "fake quant".** `QModel.run` computes exactly what the chip will:
   int8 activations, int32 accumulators, fixed-point requantization with round-half-up.
   The reported int8 accuracy is the accuracy of that integer program.
2. **Weights symmetric per channel, activations asymmetric per tensor.** Activations after
   ReLU are all ≥ 0, so an asymmetric range (zero point -128) gives them all 256 levels
   instead of 128.
3. **ReLU and padding are free.** ReLU is a clamp at `zero_point`, and zero padding becomes
   "skip this tap" after subtracting the input zero point.
4. **Global average pooling keeps its input scale**, so it is a sum and a rounded integer
   division, with no multiplier.
5. **Scales are rounded to float32 when chosen**, because that is how the file stores them:
   the Python model and the exported file can never disagree.
6. **A C reference runtime** reads the binary file and runs it. Tests require it to be
   bit-identical to the Python integer model, so the format spec, the writer and the
   integer maths are all checked against an independent implementation. It verifies
   magic, version, size, CRC-32 and every layer shape before running.
7. **The front end is part of the file**: MFCC settings and the per-coefficient
   normalisation, so WakeChip's DSP produces the same input the model was trained on.

### File format (WakeChip v1, little-endian)

Header (32 B: magic `WKCH`, version, layer count, input shape, classes, input scale and
zero point, file size), front end (MFCC config + normalisation mean/std), one record per
layer (type, fused-ReLU flag, shape, stride, padding, groups, zero points, scales, int8
weights padded to 4 bytes, int32 bias, int32 multiplier, int32 shift per output channel),
and a CRC-32 footer. Full byte layout: `src/tinytorch/wakechip.py`.

### Testing

- `tests/test_quant.py`: BN folding reproduces the float network; 0 is exact for any
  range; weight error ≤ scale/2; per-channel beats per-tensor on uneven channels; ~6 dB
  per bit; fixed-point multipliers accurate to 2⁻³⁰; `requantize` equals exact Python-int
  arithmetic; per-layer SQNR > 20 dB and > 90% argmax agreement on a random network;
  integer average pool rounding; export/load round trip; CRC catches corruption; the C
  runtime is bit-exact and rejects corrupted files.

### Results (`python examples/quantize_kws.py`, 5,092 test clips)

| model | test accuracy |
|---|---|
| float32 (TinyTorch) | 95.21% |
| float32, BatchNorm folded | 95.21% |
| int8 per-channel weights, min/max calibration | 94.89% |
| int8 per-tensor weights, min/max calibration | 94.93% |
| **int8 per-channel weights, percentile calibration (exported)** | **94.93%** |
| int8 per-tensor weights, percentile calibration | 95.17% |
| C runtime on the exported file | 94.93% (bit-exact with Python on all clips) |

The int8 model loses 0.28 points and agrees with the float model on 99.4% of clips. The
differences between the four int8 variants (≤ 0.3 points, ~14 clips) are within noise on
this test set, even though per-channel weights have 3-12 dB higher SQNR on every layer.
The model is robust because each layer's error is far below the signal: weights at 42-53
dB, activations at 25-34 dB.

Weight precision sweep (activations kept at int8): 8 bits 94.93%, 7: 94.84%, 6: 94.82%,
5: 94.82%, 4: 93.13%, 3: 75.47%. Five-bit weights would be essentially free; below 4 bits
post-training quantization breaks down and would need quantization-aware training.

Activation SQNR falls from 37 dB at the input to ~25 dB after the 8th conv: each layer adds
its own rounding noise and the noise accumulates, the classic argument for keeping
networks for int8 hardware shallow or re-calibrating per layer.

Deployment numbers: the `.wkch` file is **32,000 bytes** (24,320 bytes of int8 weights)
vs 101,936 bytes of float32 parameters (3.2x smaller), 589,568 multiply-accumulates per
1 s window, and the unoptimised scalar C runtime takes 1.2 ms per window on the dev CPU.

![SQNR per layer](img/quant_sqnr.png)
![accuracy vs bits](img/quant_bits.png)
