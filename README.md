# TinyTorch

[![CI](https://github.com/sepfivepencer/tinytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/sepfivepencer/tinytorch/actions/workflows/ci.yml)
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
| 2 | Linear, Conv1d (im2col), ReLU, Softmax, cross-entropy, SGD, Adam, MNIST | ✅ done |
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

## Training a model

```python
import tinytorch.nn as nn
import tinytorch.nn.functional as F
from tinytorch import Tensor, optim

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = optim.Adam(model.parameters(), lr=1e-3)
for xb, yb in batches:
    opt.zero_grad()
    loss = F.cross_entropy(model(Tensor(xb)), yb)
    loss.backward()
    opt.step()
```

## What's inside

Stage 2: `nn.Module` / `Parameter`, `Linear`, `Conv1d` (im2col, stride, padding, groups /
depthwise), `ReLU`, `Softmax`, `Flatten`, `Sequential`, fused `cross_entropy`, and
`SGD` (momentum, weight decay) + `Adam`, all matching PyTorch to 1e-10 in tests.

Stage 1:

- `Tensor` wrapping a NumPy array, with `+ - * / ** @`, `exp log tanh relu`,
  `sum mean max` (any axis), `reshape transpose`, and indexing.
- Full NumPy broadcasting in both forward and backward passes.
- `backward()` via an iterative topological sort (safe on 20,000+ node graphs).
- `no_grad()` for inference, gradient accumulation, `zero_grad()`, `detach()`.
- `gradcheck()`: every op is verified against central finite differences, and a small
  MLP is verified against PyTorch to 1e-10.

## MNIST: TinyTorch vs PyTorch

Same architecture, same initial weights, same mini-batches, 5 epochs of Adam:

| model | params | TinyTorch | PyTorch |
|---|---|---|---|
| MLP 784-128-10 | 101,770 | **96.92%** | 96.91% |
| depthwise-separable 1-D CNN | 38,890 | **96.98%** | 96.91% |

![MNIST training curves](docs/img/mnist_curves.png)

```bash
pip install -e ".[dev,examples]"
python examples/train_mnist.py --epochs 5
```

GFLOPS vs NumPy (stage 3) will appear here.

## Layout

```
src/tinytorch/   framework code (tensor, autograd, gradcheck, nn/, optim, data)
examples/        training scripts (MNIST vs PyTorch)
tests/           pytest suite, PyTorch used only as a reference
docs/design.md   design decisions per stage
notebooks/       reproducible walkthrough
```

See [docs/design.md](docs/design.md) for how and why it works.

## License

MIT
