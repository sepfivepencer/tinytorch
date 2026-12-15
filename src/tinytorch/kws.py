"""Keyword spotting (wake-word) pipeline: Speech Commands data, DS-CNN model, streaming.

Task: the standard 12-class Speech Commands benchmark (Warden 2018): 10 keywords, plus
"_silence_" (background noise only) and "_unknown_" (any other word). Any keyword can be
the wake word in the live demo; the "unknown" class is what keeps other speech from
triggering it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio, nn
from .autograd import no_grad
from .tensor import Tensor

SR = 16000
WORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
LABELS = ("_silence_", "_unknown_", *WORDS)
SILENCE, UNKNOWN = 0, 1
NOISE_DIR = "_background_noise_"


# ---------------------------------------------------------------- dataset
def split_of(rel_path: str, val: set[str], test: set[str]) -> str:
    return "test" if rel_path in test else "val" if rel_path in val else "train"


def list_clips(root: str | Path) -> dict[str, list[tuple[str, int]]]:
    """Every word clip, by split, as (relative path, label index). Unknown words -> 1."""
    root = Path(root)
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    out: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name != NOISE_DIR):
        label = LABELS.index(d.name) if d.name in WORDS else UNKNOWN
        for wav in sorted(d.glob("*.wav")):
            rel = f"{d.name}/{wav.name}"
            out[split_of(rel, val, test)].append((rel, label))
    return out


def balance(
    clips: list[tuple[str, int]],
    rng: np.random.Generator,
    unknown_frac: float = 0.1,
    silence_frac: float = 0.1,
) -> list[tuple[str | None, int]]:
    """Keep every keyword clip; add unknown and silence entries so each is ~10% of the
    split (the TensorFlow reference recipe). Silence entries have path None."""
    known = [c for c in clips if c[1] != UNKNOWN]
    unknown = [c for c in clips if c[1] == UNKNOWN]
    n_extra = int(round(len(known) * unknown_frac / (1 - unknown_frac - silence_frac)))
    pick = rng.choice(len(unknown), size=min(n_extra, len(unknown)), replace=False)
    items: list[tuple[str | None, int]] = [*known, *(unknown[i] for i in sorted(pick))]
    items += [(None, SILENCE)] * n_extra
    return items


def load_noise(root: str | Path) -> list[np.ndarray]:
    return [audio.read_wav(p)[0] for p in sorted((Path(root) / NOISE_DIR).glob("*.wav"))]


def random_noise(noise: list[np.ndarray], rng: np.random.Generator, n: int = SR) -> np.ndarray:
    clip = noise[rng.integers(len(noise))]
    start = rng.integers(0, len(clip) - n)
    return clip[start : start + n]


def load_clips(
    root: str | Path,
    items: list[tuple[str | None, int]],
    noise: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """-> (waveforms (N, 16000) float32, labels (N,)). Silence = noise at a random volume."""
    root = Path(root)
    x = np.zeros((len(items), SR), dtype=np.float32)
    y = np.array([label for _, label in items], dtype=np.int64)
    for i, (rel, _) in enumerate(items):
        if rel is None:
            x[i] = random_noise(noise, rng) * rng.uniform(0.0, 1.0)
        else:
            x[i] = audio.fix_length(audio.read_wav(root / rel)[0], SR)
    return x, y


def augment(
    x: np.ndarray,
    y: np.ndarray,
    noise: list[np.ndarray],
    rng: np.random.Generator,
    shift_ms: float = 100.0,
    noise_prob: float = 0.8,
    noise_max: float = 0.1,
) -> np.ndarray:
    """Random time shift (+-100 ms) and mixed-in background noise, per clip.

    Real wake-word audio is never perfectly centred or perfectly quiet, so the model must
    not be either. Silence clips are left as they are (they are noise already).
    """
    out = np.empty_like(x)
    max_shift = int(SR * shift_ms / 1000)
    for i in range(len(x)):
        s = rng.integers(-max_shift, max_shift + 1)
        out[i] = np.roll(x[i], s)
        if s > 0:
            out[i, :s] = 0
        elif s < 0:
            out[i, s:] = 0
        if y[i] != SILENCE and rng.random() < noise_prob:
            out[i] += random_noise(noise, rng) * rng.uniform(0.0, noise_max)
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------- features
@dataclass
class Normalizer:
    """Per-coefficient standardisation, fitted on the training set only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, feats: np.ndarray) -> Normalizer:  # feats (N, C, L)
        return cls(feats.mean(axis=(0, 2))[:, None], feats.std(axis=(0, 2))[:, None] + 1e-5)

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        return ((feats - self.mean) / self.std).astype(np.float32)


def features(x: np.ndarray, cfg: audio.MFCCConfig, batch: int = 2000) -> np.ndarray:
    return np.concatenate([audio.mfcc(x[i : i + batch], cfg) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- model
def ds_cnn(n_mfcc: int = 20, n_classes: int = len(LABELS), width: int = 64, blocks: int = 4):
    """Depthwise-separable CNN over time (1-D DS-CNN).

    MFCC coefficients are channels and the 49 frames are the time axis. A strided
    regular conv makes the first features; then each block is depthwise (one 3-tap filter
    per channel, mixes time) + pointwise (1x1, mixes channels), each with BatchNorm and
    ReLU. Global average pooling over time and one Linear layer classify. ~26k params.
    """
    layers: list[nn.Module] = [
        nn.Conv1d(n_mfcc, width, 5, stride=2, padding=2, bias=False),
        nn.BatchNorm1d(width),
        nn.ReLU(),
    ]
    for _ in range(blocks):
        layers += [
            nn.Conv1d(width, width, 3, padding=1, groups=width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        ]
    layers += [nn.GlobalAvgPool1d(), nn.Dropout(0.1), nn.Linear(width, n_classes)]
    return nn.Sequential(*layers)


@dataclass
class KWSModel:
    """Everything needed to go from a waveform to class probabilities."""

    net: nn.Module
    norm: Normalizer
    cfg: audio.MFCCConfig = field(default_factory=audio.MFCCConfig)
    labels: tuple[str, ...] = LABELS
    arch: dict = field(default_factory=dict)

    def logits(self, waveforms: np.ndarray) -> np.ndarray:
        """(N, 16000) or (16000,) -> (N, n_classes) logits."""
        x = np.atleast_2d(waveforms)
        feats = self.norm(features(x, self.cfg))
        self.net.eval()
        with no_grad():
            return self.net(Tensor(feats)).data

    def probs(self, waveforms: np.ndarray) -> np.ndarray:
        z = self.logits(waveforms)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def save(self, path: str | Path) -> None:
        meta = {
            "labels": list(self.labels),
            "mfcc": self.cfg.to_dict(),
            "arch": self.arch,
        }
        arrays = {f"net.{k}": v for k, v in self.net.state_dict().items()}
        np.savez_compressed(
            path, meta=json.dumps(meta), norm_mean=self.norm.mean, norm_std=self.norm.std, **arrays
        )

    @classmethod
    def load(cls, path: str | Path) -> KWSModel:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        net = ds_cnn(**meta["arch"])
        net.load_state_dict({k[4:]: z[k] for k in z.files if k.startswith("net.")})
        net.eval()
        return cls(
            net,
            Normalizer(z["norm_mean"], z["norm_std"]),
            audio.MFCCConfig(**meta["mfcc"]),
            tuple(meta["labels"]),
            meta["arch"],
        )


# ---------------------------------------------------------------- streaming
@dataclass
class Detection:
    time: float  # seconds since the stream started (end of the 1 s window)
    label: str
    prob: float


class StreamingDetector:
    """Run a 1-second classifier on a live stream.

    Audio arrives in arbitrary chunks. Every `hop` seconds we classify the most recent 1 s
    window, average the probabilities of the last `smooth` windows (a word spans several
    windows; a single noisy window should not fire), and report a detection when a
    keyword's smoothed probability passes `threshold`. After firing, that keyword is
    muted for `cooldown` seconds so one utterance gives one detection.
    """

    def __init__(
        self,
        predict: Callable[[np.ndarray], np.ndarray],
        labels: tuple[str, ...] = LABELS,
        hop: float = 0.1,
        smooth: int = 3,
        threshold: float = 0.7,
        cooldown: float = 1.0,
        wake_words: tuple[str, ...] | None = None,
    ):
        self.predict, self.labels = predict, labels
        self.hop_n = int(round(hop * SR))
        self.smooth, self.threshold, self.cooldown = smooth, threshold, cooldown
        self.wake = set(wake_words) if wake_words else {w for w in labels if w[0] != "_"}
        self.buffer = np.zeros(SR, dtype=np.float32)
        self.samples = 0  # total samples received
        self.pending = 0  # samples since the last classification
        self.history: list[np.ndarray] = []
        self.last_fire: dict[str, float] = {}
        self.latest = np.zeros(len(labels))

    def push(self, chunk: np.ndarray) -> list[Detection]:
        events: list[Detection] = []
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        while len(chunk):
            take = min(len(chunk), self.hop_n - self.pending)
            self.buffer = np.concatenate([self.buffer[take:], chunk[:take]])
            chunk = chunk[take:]
            self.samples += take
            self.pending += take
            if self.pending == self.hop_n:
                self.pending = 0
                events += self._classify()
        return events

    def _classify(self) -> list[Detection]:
        p = np.asarray(self.predict(self.buffer)).reshape(-1)
        self.history = [*self.history[-(self.smooth - 1) :], p] if self.smooth > 1 else [p]
        self.latest = np.mean(self.history, axis=0)
        now = self.samples / SR
        best = int(np.argmax(self.latest))
        label, prob = self.labels[best], float(self.latest[best])
        if label in self.wake and prob >= self.threshold:
            if now - self.last_fire.get(label, -np.inf) >= self.cooldown:
                self.last_fire[label] = now
                return [Detection(now, label, prob)]
        return []
