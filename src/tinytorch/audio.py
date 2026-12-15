"""Audio front end, from scratch: FFT -> power spectrogram -> mel filterbank -> log -> DCT.

    feats = audio.mfcc(waveform)            # (n_mfcc, frames) or (batch, n_mfcc, frames)

Every block is a small piece of linear algebra:

- **FFT** (Cooley-Tukey, radix 2): the DFT is a matrix-vector product with an N x N
  matrix of roots of unity. That matrix factors into log2(N) sparse "butterfly" stages,
  so the product costs O(N log N) instead of O(N^2).
- **Mel filterbank**: a (n_mels x n_fft/2+1) matrix of triangles, spaced evenly on the
  mel scale (which tracks how humans hear pitch). One matmul turns 257 linear-frequency
  bins into 40 perceptual bands.
- **DCT-II**: an orthonormal matrix that decorrelates the log-mel bands; keeping the first
  coefficients is a cheap form of compression (like PCA with a fixed basis).

The default configuration gives 49 frames x 20 coefficients for one second at 16 kHz
(32 ms windows, 20 ms hop), the input of the stage 4 wake-word model.
"""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- FFT
def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


_BASE = 16  # first log2(_BASE) stages are done at once as a small dense DFT matmul


def _base_matrix(base: int, dtype) -> np.ndarray:
    """M[j, k] = w^(bitrev(j) k): DFT of a block whose inputs arrive in bit-reversed order."""
    rev = _bit_reverse_indices(base)
    return np.exp(-2j * np.pi * np.outer(rev, np.arange(base)) / base).astype(dtype)


def fft(x: np.ndarray, dtype=np.complex128) -> np.ndarray:
    """Discrete Fourier transform along the last axis. Length must be a power of two.

    Iterative radix-2 Cooley-Tukey: reorder the input by bit-reversed index, then merge
    pairs of half-size DFTs `size/2 -> size` for size = 2, 4, ..., N:

        X[k]          = E[k] + w^k O[k]
        X[k + size/2] = E[k] - w^k O[k],     w = exp(-2 pi i / size)

    Each stage is vectorised over every block and every batch row at once. For speed the
    first 4 stages (blocks of 16) are replaced by one small dense DFT matmul, which does
    the same maths but runs in BLAS instead of 4 passes over memory.
    `dtype=np.complex64` halves memory traffic (used by the MFCC front end).
    """
    x = np.asarray(x).astype(dtype, copy=False)
    n = x.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError(f"fft length must be a power of two, got {n}")
    batch = x.shape[:-1]
    out = x[..., _bit_reverse_indices(n)]
    size = 2
    if n >= _BASE:
        blocks = out.reshape(*batch, n // _BASE, _BASE)
        out = (blocks @ _base_matrix(_BASE, dtype)).reshape(*batch, n)
        size = 2 * _BASE
    while size <= n:
        half = size // 2
        twiddle = np.exp(-2j * np.pi * np.arange(half) / size).astype(dtype)
        blocks = out.reshape(*batch, n // size, size)
        even, odd = blocks[..., :half], blocks[..., half:] * twiddle
        out = np.concatenate([even + odd, even - odd], axis=-1).reshape(*batch, n)
        size *= 2
    return out


def ifft(x: np.ndarray) -> np.ndarray:
    """Inverse DFT via the conjugate trick: ifft(X) = conj(fft(conj(X))) / N."""
    x = np.asarray(x, dtype=np.complex128)
    return np.conj(fft(np.conj(x))) / x.shape[-1]


def rfft(x: np.ndarray, dtype=np.complex128) -> np.ndarray:
    """FFT of a real signal, keeping the N/2 + 1 non-redundant bins.

    Uses the "two real FFTs for the price of one complex FFT of half length" trick:
    pack even samples as the real part and odd samples as the imaginary part.
    """
    real = np.float32 if dtype == np.complex64 else np.float64
    x = np.asarray(x, dtype=real)
    n = x.shape[-1]
    if n == 1:
        return x.astype(dtype)
    half = n // 2
    z = np.empty((*x.shape[:-1], half), dtype=dtype)
    z.real, z.imag = x[..., 0::2], x[..., 1::2]
    z = fft(z, dtype)  # length n/2
    zc = np.conj(np.roll(z[..., ::-1], 1, axis=-1))  # Z[(n/2 - k) mod n/2]*
    even = 0.5 * (z + zc)  # FFT of even samples
    odd = -0.5j * (z - zc)  # FFT of odd samples
    k = np.arange(half)
    out = np.empty((*x.shape[:-1], half + 1), dtype=dtype)
    out[..., :half] = even + np.exp(-2j * np.pi * k / n).astype(dtype) * odd
    out[..., half] = even[..., 0] - odd[..., 0]
    return out


# ---------------------------------------------------------------- framing
def hann(n: int) -> np.ndarray:
    """Periodic Hann window (the right one for spectral analysis with overlap)."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def frame(x: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """(..., T) -> (..., n_frames, frame_length) overlapping views (no padding)."""
    windows = np.lib.stride_tricks.sliding_window_view(x, frame_length, axis=-1)
    return windows[..., ::hop, :]


def power_spectrogram(
    x: np.ndarray, n_fft: int = 512, hop: int = 320, dtype=np.complex128
) -> np.ndarray:
    """|rfft(window * frame)|^2 for every frame: (..., n_frames, n_fft // 2 + 1)."""
    real = np.float32 if dtype == np.complex64 else np.float64
    frames = frame(np.asarray(x, dtype=real), n_fft, hop) * hann(n_fft).astype(real)
    spec = rfft(frames, dtype)
    return spec.real**2 + spec.imag**2


# ---------------------------------------------------------------- mel + DCT
def hz_to_mel(f):
    """HTK mel scale: roughly linear below 1 kHz, logarithmic above."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int = 40, n_fft: int = 512, sr: int = 16000, fmin: float = 20.0, fmax: float = 7600.0
) -> np.ndarray:
    """(n_mels, n_fft // 2 + 1) matrix of triangular filters with peak 1.

    n_mels + 2 points evenly spaced in mel define the triangles: filter i rises from point
    i to i+1 and falls to i+2, so neighbouring triangles overlap and sum to 1.
    """
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.arange(n_fft // 2 + 1) * sr / n_fft  # centre frequency of every FFT bin
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bins - lo) / (mid - lo)
    falling = (hi - bins) / (hi - mid)
    return np.maximum(0.0, np.minimum(rising, falling))


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """First n_out rows of the orthonormal DCT-II matrix (n_in x n_in)."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    d = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in)) * np.sqrt(2.0 / n_in)
    d[0] /= np.sqrt(2.0)
    return d


@dataclass(frozen=True)
class MFCCConfig:
    sr: int = 16000
    n_fft: int = 512  # 32 ms window
    hop: int = 320  # 20 ms hop -> 49 frames per second
    n_mels: int = 40
    n_mfcc: int = 20
    fmin: float = 20.0
    fmax: float = 7600.0
    log_eps: float = 1e-6

    def to_dict(self) -> dict:
        return asdict(self)


_CACHE: dict[MFCCConfig, tuple[np.ndarray, np.ndarray]] = {}


def _matrices(cfg: MFCCConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg not in _CACHE:
        fb = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sr, cfg.fmin, cfg.fmax)
        _CACHE[cfg] = (fb.T.copy(), dct_matrix(cfg.n_mfcc, cfg.n_mels).T.copy())
    return _CACHE[cfg]


def log_mel(x: np.ndarray, cfg: MFCCConfig = MFCCConfig()) -> np.ndarray:  # noqa: B008
    """(..., T) waveform -> (..., n_frames, n_mels) log mel energies."""
    fb_t, _ = _matrices(cfg)
    # complex64 is plenty for features that go through a log, and twice as fast.
    power = power_spectrogram(x, cfg.n_fft, cfg.hop, dtype=np.complex64)
    return np.log(power @ fb_t.astype(np.float32) + np.float32(cfg.log_eps))


def mfcc(x: np.ndarray, cfg: MFCCConfig = MFCCConfig()) -> np.ndarray:  # noqa: B008
    """(..., T) waveform in [-1, 1] -> (..., n_mfcc, n_frames) float32 MFCCs.

    Channels-first, so a batch of clips is directly the (N, C, L) input of Conv1d.
    """
    _, dct_t = _matrices(cfg)
    feats = log_mel(x, cfg) @ dct_t.astype(np.float32)
    return np.swapaxes(feats, -1, -2).astype(np.float32)


# ---------------------------------------------------------------- WAV I/O
def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV -> (float32 samples in [-1, 1], sample rate). Mono (first channel)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM is supported")
        sr, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (data[::ch].astype(np.float32) / 32768.0), sr


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    pcm = np.clip(np.round(np.asarray(x) * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or cut the last axis to exactly n samples."""
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)
