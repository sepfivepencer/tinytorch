# TinyTorch

[![CI](https://github.com/sepfivepencer/tinytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/sepfivepencer/tinytorch/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A small deep learning framework written from scratch in Python + NumPy, with its own
C matrix-multiply core, used to train a 25k-parameter wake-word model and ship it as an
int8 binary for a simulated chip (WakeChip).

**Why:** voice assistants usually stream audio to the cloud just to detect a wake word,
which costs power and privacy. TinyTorch trains a model small enough to listen locally:
95.2% on the 12-class Speech Commands benchmark, 32 KB once quantized to int8.

![Live wake-word demo](docs/img/demo.gif)

*Streaming detection on Speech Commands test clips mixed into background noise:
`python examples/wakeword_demo.py --synthetic`. Drop `--synthetic` to use your microphone.*

## Results

| | |
|---|---|
| Autograd | every op gradchecked; MLP gradients match PyTorch to 1e-10 |
| MNIST (stage 2) | MLP 96.92% vs PyTorch 96.91%, 1-D DS-CNN 96.98% vs 96.91% |
| C GEMM (stage 3) | 106 GFLOPS on 1 core, 95-98% of OpenBLAS single-threaded, ~500x a naive loop |
| Wake word (stage 4) | 25,484-param DS-CNN, **95.21%** test accuracy (PyTorch twin: 94.89%) |
| int8 (stage 5) | **94.93%** (-0.28 pts), 32,000-byte file (3.2x smaller), C runtime bit-exact |

| GEMM: GFLOPS vs NumPy | Wake-word training vs PyTorch |
|---|---|
| ![GFLOPS](docs/img/gemm_gflops.png) | ![KWS curves](docs/img/kws_curves.png) |

| PCA (via SVD) of raw MFCCs vs learned embedding | int8 error per layer |
|---|---|
| ![PCA](docs/img/kws_pca.png) | ![SQNR](docs/img/quant_sqnr.png) |

![MNIST training curves](docs/img/mnist_curves.png)

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Tensor + reverse-mode autograd, numerical gradient checks | ✅ done |
| 2 | Linear, Conv1d (im2col), ReLU, Softmax, cross-entropy, SGD, Adam, MNIST | ✅ done |
| 3 | Blocked GEMM in C (SIMD + threads), GFLOPS benchmark | ✅ done |
| 4 | FFT + mel + MFCC, DS-CNN on Speech Commands, PCA via SVD, live demo | ✅ done |
| 5 | Post-training int8 quantization, error analysis, export for WakeChip | ✅ done |

## Quick start

```bash
pip install -e ".[dev]"      # needs a C compiler (gcc/clang) for the C parts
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

Classify a clip with the trained model, in float and in int8:

```python
from tinytorch import audio, kws, wakechip

model = kws.KWSModel.load("models/kws_dscnn.npz")
wav, _ = audio.read_wav("examples/samples/yes.wav")
x = audio.fix_length(wav, 16000)
print(model.labels[model.probs(x).argmax()])  # float32 -> yes

int8 = wakechip.load("models/kws_dscnn.wkch")  # what WakeChip runs
feats = model.norm(audio.mfcc(x[None]))
print(model.labels[int8.logits(feats).argmax()])  # int8 -> yes
```

## Reproduce

```bash
pip install -e ".[dev,examples]"
python examples/train_mnist.py --epochs 5           # stage 2
python examples/bench_gemm.py                       # stage 3 -> docs/img/gemm_gflops.png

# stage 4: Speech Commands v0.02 (2.3 GB, CC BY 4.0)
mkdir -p data/speech_commands && curl -L \
  https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz \
  | tar xz -C data/speech_commands
python examples/train_kws.py --epochs 40 --torch    # ~35 min on 4 CPU cores
python examples/pca_features.py
pip install -e ".[audio]" && python examples/wakeword_demo.py --wake yes   # microphone

python examples/quantize_kws.py                     # stage 5 -> models/kws_dscnn.wkch
python examples/wakeword_demo.py --int8             # live demo on the int8 model
```

The walkthrough notebook `notebooks/tinytorch_walkthrough.ipynb` runs every stage on small
inputs (and the bundled sample clips) without downloading anything except MNIST.

## What's inside

**Stage 5: quantization + WakeChip export.** BatchNorm folding, per-channel symmetric
int8 weights, asymmetric int8 activations (min/max or percentile calibration), int32
biases and fixed-point requantization multipliers. `QModel.run` is integer-only. The
`.wkch` binary format (header, MFCC front end, per-layer records, CRC-32) is specified in
`src/tinytorch/wakechip.py`, and `csrc/wakechip.c` is a malloc-free C99 reference runtime
that reproduces the Python integer model bit for bit.

**Stage 4: wake word.** Radix-2 Cooley-Tukey FFT, real FFT, Hann window, mel filterbank,
DCT-II and MFCC (all checked against NumPy/SciPy); `BatchNorm1d`, `Dropout`,
`GlobalAvgPool1d`; Speech Commands pipeline with silence/unknown classes and noise
augmentation; a 1-D depthwise-separable CNN; PCA via SVD; a streaming detector with
smoothing and cooldown, used by the terminal demo.

**Stage 3: performance.** `csrc/gemm.c`: Goto/BLIS blocking with packed panels, a 6x32
(AVX-512) or 6x16 register micro-kernel written with portable GCC/Clang vector
extensions (AVX-512, AVX2 or NEON), pthreads over row stripes. Compiled on first use with
the system compiler and loaded with ctypes. `tinytorch.set_matmul_backend("c")` routes
every float32 matmul (and so Linear and Conv1d) through it.

**Stage 2: layers + optimizers.** `Module` / `Parameter`, `Linear`, `Conv1d` (im2col,
stride, padding, groups / depthwise), `ReLU`, `Softmax`, `Flatten`, `Sequential`, fused
`cross_entropy`, `SGD` (momentum, weight decay) and `Adam`, all matching PyTorch to 1e-10.

**Stage 1: autograd.** `Tensor` over a NumPy array with `+ - * / ** @`, `exp log tanh
relu`, `sum mean max`, `reshape transpose`, indexing, full broadcasting, iterative
topological-sort `backward()`, `no_grad()`, and `gradcheck()`.

## Layout

```
src/tinytorch/        tensor, autograd, gradcheck, nn/, optim, data,
                      gemm (+ csrc/gemm.c), audio, kws, linalg, quant,
                      wakechip (+ csrc/wakechip.c)
examples/             training, benchmark, PCA, quantization and demo scripts
models/               trained float model (.npz) and int8 WakeChip model (.wkch)
tests/                pytest suite (212 tests), PyTorch used only as a reference
docs/design.md        concepts and design decisions per stage, with results
notebooks/            reproducible walkthrough
```

See [docs/design.md](docs/design.md) for how and why it works.

## License

MIT. Sample clips in `examples/samples/` are from Speech Commands (CC BY 4.0).
