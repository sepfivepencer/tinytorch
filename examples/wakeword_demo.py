"""Live wake-word detection in the terminal.

    python examples/wakeword_demo.py                      # microphone (needs sounddevice)
    python examples/wakeword_demo.py --wake yes go        # only these words trigger
    python examples/wakeword_demo.py --wav recording.wav  # replay a file in real time
    python examples/wakeword_demo.py --int8               # run the int8 WakeChip model
    python examples/wakeword_demo.py --synthetic --gif docs/img/demo.gif
        # stream built from Speech Commands test clips, rendered as a GIF (README demo)

Every 100 ms the last 1 s of audio goes through MFCC -> DS-CNN; probabilities are
averaged over 3 windows and a keyword fires when it passes the threshold.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from tinytorch import audio, kws, wakechip

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1600  # 100 ms at 16 kHz


def make_predict(model: kws.KWSModel, int8_path: Path | None):
    if int8_path is None:
        return lambda w: model.probs(w)[0]
    qm = wakechip.load(int8_path)  # integer-only path, bit-exact with the C runtime

    def predict(w):
        feats = model.norm(audio.mfcc(w[None], model.cfg))
        z = qm.logits(feats)[0]
        e = np.exp(z - z.max())
        return e / e.sum()

    return predict


# ---------------------------------------------------------------- terminal UI
def bar(p: float, width: int = 30) -> str:
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)


def render(det: kws.StreamingDetector, t: float, level: float, events: list) -> list[str]:
    p = det.latest
    top = np.argsort(p)[::-1][:3]
    lines = [
        f"TinyTorch wake-word demo   t = {t:5.1f} s   mic {bar(min(level * 4, 1.0), 12)}",
        "",
    ]
    for i in top:
        name = det.labels[i].strip("_")
        lines.append(f"  {name:>8s} {bar(float(p[i]))} {p[i]:5.2f}")
    lines += ["", "  detections:"]
    for e in events[-4:]:
        lines.append(f"    [{e.time:5.1f} s]  >>> {e.label.upper():6s} ({e.prob:.2f})")
    return lines


def run_stream(chunks, det: kws.StreamingDetector, realtime: bool, frames: list | None):
    events: list[kws.Detection] = []
    shown = 0
    t0 = time.time()
    for i, chunk in enumerate(chunks):
        events += det.push(chunk)
        t = det.samples / kws.SR
        lines = render(det, t, float(np.sqrt(np.mean(chunk**2))), events)
        if frames is not None:
            frames.append(lines)
        else:
            sys.stdout.write("\x1b[H\x1b[J" + "\n".join(lines) + "\n")
            sys.stdout.flush()
        if len(events) > shown and frames is None:
            sys.stdout.write("\a")  # terminal bell on detection
            shown = len(events)
        if realtime:
            time.sleep(max(0.0, (i + 1) * CHUNK / kws.SR - (time.time() - t0)))
    return events


def mic_chunks():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        sys.exit(f"microphone needs `pip install sounddevice` (and PortAudio): {e}")
    import queue

    q: queue.Queue = queue.Queue()
    with sd.InputStream(
        samplerate=kws.SR,
        channels=1,
        blocksize=CHUNK,
        dtype="float32",
        callback=lambda data, *_: q.put(data[:, 0].copy()),
    ):
        while True:
            yield q.get()


def synthetic_stream(seed: int = 3) -> tuple[np.ndarray, list[tuple[float, str]]]:
    """Background noise with test-set words dropped in: (waveform, [(start s, word)])."""
    cache = sorted((ROOT / "data").glob("kws_features_aug*_mfcc*.npz"))
    if not cache:
        sys.exit("run examples/train_kws.py first (it caches the test clips)")
    z = np.load(cache[0])
    wavs, labels = z["wav_test"].astype(np.float32) / 32767, z["y_test"]
    rng = np.random.default_rng(seed)
    script = ["yes", "_unknown_", "go", "no", "_unknown_", "stop", "left"]
    total = 1.0 + 1.6 * len(script)
    stream = rng.normal(0, 0.003, int(total * kws.SR)).astype(np.float32)
    truth = []
    for j, word in enumerate(script):
        idx = rng.choice(np.flatnonzero(labels == kws.LABELS.index(word)))
        start = 1.0 + 1.6 * j
        s = int(start * kws.SR)
        stream[s : s + kws.SR] += wavs[idx]
        truth.append((start, word))
    return np.clip(stream, -1, 1), truth


def write_gif(frames: list[list[str]], path: Path, every: int = 1) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    w, h, pad, lh = 640, 250, 16, 21
    images = []
    for lines in frames[::every]:
        img = Image.new("RGB", (w, h), "#1b1b1b")
        d = ImageDraw.Draw(img)
        for k, line in enumerate(lines):
            color = "#7ee787" if ">>>" in line else "#e6e6e6" if k else "#79c0ff"
            d.text((pad, pad + k * lh), line, font=font, fill=color)
        images.append(img.convert("P", palette=Image.ADAPTIVE, colors=16))
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=int(1000 * CHUNK / kws.SR * every),
        optimize=True,
    )
    print(f"wrote {path} ({len(images)} frames)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "kws_dscnn.npz")
    ap.add_argument(
        "--int8",
        nargs="?",
        const=ROOT / "models" / "kws_dscnn.wkch",
        type=Path,
        default=None,
        help="use the int8 .wkch model (integer inference)",
    )
    ap.add_argument("--wake", nargs="*", default=None, help="keywords that trigger")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--gif", type=Path)
    args = ap.parse_args()

    model = kws.KWSModel.load(args.model)
    det = kws.StreamingDetector(
        make_predict(model, args.int8), model.labels, threshold=args.threshold,
        wake_words=tuple(args.wake) if args.wake else None,
    )  # fmt: skip
    frames = [] if args.gif else None
    if args.synthetic or args.wav:
        if args.wav:
            wav, sr = audio.read_wav(args.wav)
            if sr != kws.SR:
                sys.exit("please give a 16 kHz WAV")
            truth = []
        else:
            wav, truth = synthetic_stream()
        chunks = (wav[i : i + CHUNK] for i in range(0, len(wav), CHUNK))
        events = run_stream(chunks, det, realtime=frames is None, frames=frames)
        if truth:
            print("spoken:   ", ", ".join(f"{w.strip('_')}@{t:.1f}s" for t, w in truth))
            print("detected: ", ", ".join(f"{e.label}@{e.time:.1f}s" for e in events))
        if frames is not None:
            write_gif(frames, args.gif)
    else:
        run_stream(mic_chunks(), det, realtime=False, frames=None)


if __name__ == "__main__":
    main()
