"""Stage 4: dataset splitting, augmentation, DS-CNN model, save/load, streaming detector."""

import numpy as np
import pytest

from tinytorch import audio, kws


@pytest.fixture
def fake_root(tmp_path, rng):
    """A tiny Speech-Commands-shaped folder: 3 keywords + 2 other words + noise."""
    names = {"yes": 6, "no": 6, "go": 6, "cat": 5, "dog": 5}
    val, test = [], []
    for word, n in names.items():
        (tmp_path / word).mkdir()
        for i in range(n):
            rel = f"{word}/spk{i}_nohash_0.wav"
            audio.write_wav(tmp_path / rel, rng.uniform(-0.3, 0.3, 12000), kws.SR)
            (val if i == 0 else test if i == 1 else []).append(rel)
    (tmp_path / "validation_list.txt").write_text("\n".join(val))
    (tmp_path / "testing_list.txt").write_text("\n".join(test))
    (tmp_path / kws.NOISE_DIR).mkdir()
    audio.write_wav(tmp_path / kws.NOISE_DIR / "white.wav", rng.uniform(-0.5, 0.5, 40000), 16000)
    return tmp_path


def test_list_clips_splits_and_labels(fake_root):
    clips = kws.list_clips(fake_root)
    assert len(clips["val"]) == 5 and len(clips["test"]) == 5 and len(clips["train"]) == 18
    labels = dict(clips["train"])
    assert labels["yes/spk2_nohash_0.wav"] == kws.LABELS.index("yes")
    assert labels["cat/spk2_nohash_0.wav"] == kws.UNKNOWN
    all_paths = [p for split in clips.values() for p, _ in split]
    assert len(all_paths) == len(set(all_paths))  # no clip in two splits


def test_balance_adds_unknown_and_silence(fake_root, rng):
    train = kws.list_clips(fake_root)["train"]
    items = kws.balance(train, rng, unknown_frac=0.1, silence_frac=0.1)
    labels = np.array([y for _, y in items])
    n_known = (labels >= 2).sum()
    assert n_known == 12
    # 12 keyword clips are 80% -> 1.5 unknown and 1.5 silence, rounded to 2 each
    assert (labels == kws.UNKNOWN).sum() == 2 and (labels == kws.SILENCE).sum() == 2
    assert all(p is None for p, y in items if y == kws.SILENCE)


def test_load_clips_pads_to_one_second(fake_root, rng):
    items = kws.balance(kws.list_clips(fake_root)["train"], rng)
    noise = kws.load_noise(fake_root)
    x, y = kws.load_clips(fake_root, items, noise, rng)
    assert x.shape == (len(items), 16000) and x.dtype == np.float32
    assert (x[y != kws.SILENCE, 12000:] == 0).all()  # 0.75 s clips zero-padded


def test_augment_keeps_shape_and_range(rng):
    x = rng.uniform(-1, 1, (4, 16000)).astype(np.float32)
    y = np.array([0, 2, 3, 1])
    noise = [rng.uniform(-1, 1, 20000).astype(np.float32)]
    out = kws.augment(x, y, noise, rng)
    assert out.shape == x.shape and np.abs(out).max() <= 1.0
    assert not np.array_equal(out, x)


def test_ds_cnn_shape_and_size():
    net = kws.ds_cnn(n_mfcc=20)
    from tinytorch import Tensor

    out = net(Tensor(np.zeros((3, 20, 49), np.float32)))
    assert out.shape == (3, 12)
    assert 15_000 < net.num_parameters() < 40_000  # "tens of thousands"


def test_normalizer_fit(rng):
    f = rng.standard_normal((50, 4, 10)) * 3 + 2
    norm = kws.Normalizer.fit(f)
    z = norm(f)
    np.testing.assert_allclose(z.mean(axis=(0, 2)), 0, atol=1e-5)
    np.testing.assert_allclose(z.std(axis=(0, 2)), 1, atol=1e-3)


def test_model_save_load_roundtrip(tmp_path, rng):
    net = kws.ds_cnn(n_mfcc=20, width=16, blocks=2)
    norm = kws.Normalizer(rng.standard_normal((20, 1)), np.ones((20, 1)))
    model = kws.KWSModel(net, norm, arch={"n_mfcc": 20, "width": 16, "blocks": 2})
    x = rng.uniform(-0.2, 0.2, (2, 16000)).astype(np.float32)
    before = model.probs(x)
    model.save(tmp_path / "m.npz")
    loaded = kws.KWSModel.load(tmp_path / "m.npz")
    np.testing.assert_allclose(loaded.probs(x), before, atol=1e-6)
    np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-6)
    assert loaded.labels == kws.LABELS


def _fake_predict(signal):
    """'Hears' the word yes whenever the window's loudest sample is above 0.5."""
    p = np.full(len(kws.LABELS), 0.01)
    p[kws.LABELS.index("yes") if np.abs(signal).max() > 0.5 else kws.SILENCE] = 1.0
    return p / p.sum()


def test_streaming_detector_fires_once_per_word():
    det = kws.StreamingDetector(_fake_predict, hop=0.1, smooth=3, threshold=0.7, cooldown=1.0)
    stream = np.zeros(5 * kws.SR, dtype=np.float32)
    stream[int(2.0 * kws.SR)] = 0.9  # one "word" at t = 2 s
    events = []
    for i in range(0, len(stream), 1234):  # odd chunk size: windows must still line up
        events += det.push(stream[i : i + 1234])
    assert [e.label for e in events] == ["yes"]
    # Needs 3 consecutive windows containing the word (smoothing), so fires at ~2.3 s.
    assert 2.2 <= events[0].time <= 2.4


def test_streaming_detector_respects_wake_words():
    det = kws.StreamingDetector(_fake_predict, hop=0.1, smooth=1, wake_words=("go",))
    stream = np.zeros(2 * kws.SR, dtype=np.float32)
    stream[kws.SR] = 0.9
    assert det.push(stream) == []
