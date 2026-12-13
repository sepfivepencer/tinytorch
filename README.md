# TinyTorch

[![CI](https://github.com/OWNER/tinytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/tinytorch/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A small deep learning framework written from scratch in Python + NumPy (with a C matrix
multiply core later), used to train a tiny wake-word model that runs fully on-device.

**Why:** voice assistants usually stream audio to the cloud just to detect a wake word,
which costs power and privacy. TinyTorch trains a model with tens of thousands of
parameters whose int8 weights run locally, eventually on a simulated chip (WakeChip).

> Demo GIF: coming in stage 4 (live mic wake-word demo in the terminal).

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Tensor + reverse-mode autograd, numerical gradient checks | ✅ done |
| 2 | Linear, Conv1d (im2col), ReLU, Softmax, cross-entropy, SGD, Adam, MNIST | ⏳ |
| 3 | Blocked GEMM in C (SIMD + threads), GFLOPS benchmark | ⏳ |
| 4 | FFT + mel + MFCC, DS-CNN on Speech Commands, PCA via SVD, live demo | ⏳ |
| 5 | Post-training int8 quantization, export for WakeChip | ⏳ |

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
```

```python
from tinytorch import Tensor

x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
w = Tensor([0.5, -1.0, 2.0], requires_grad=True)
loss = (x * w).tanh().sum()
loss.backward()
print(x.grad, w.grad)
```

## What stage 1 gives you

- `Tensor` wrapping a NumPy array, with `+ - * / ** @`, `exp log tanh relu`,
  `sum mean max` (any axis), `reshape transpose`, and indexing.
- Full NumPy broadcasting in both forward and backward passes.
- `backward()` via an iterative topological sort (safe on 20,000+ node graphs).
- `no_grad()` for inference, gradient accumulation, `zero_grad()`, `detach()`.
- `gradcheck()`: every op is verified against central finite differences, and a small
  MLP is verified against PyTorch to 1e-10.

## Charts

Training curves (stage 2) and GFLOPS vs NumPy (stage 3) will appear here.

## Layout

```
src/tinytorch/   framework code (tensor.py, autograd.py, gradcheck.py)
tests/           pytest suite, PyTorch used only as a reference
docs/design.md   design decisions per stage
notebooks/       reproducible walkthrough
```

See [docs/design.md](docs/design.md) for how and why it works.

## License

MIT
