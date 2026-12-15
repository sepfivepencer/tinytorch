"""Stage 4: FFT, STFT, mel filterbank, DCT and MFCC, checked against NumPy / SciPy."""

import numpy as np
import pytest

from tinytorch import audio


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 512, 1024])
def test_fft_matches_numpy(rng, n):
    x = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    np.testing.assert_allclose(audio.fft(x), np.fft.fft(x), atol=1e-9 * n)


def test_fft_real_input_and_batch_shape(rng):
    x = rng.standard_normal((2, 5, 256))
    out = audio.fft(x)
    assert out.shape == x.shape and np.iscomplexobj(out)
    np.testing.assert_allclose(out, np.fft.fft(x), atol=1e-9)


def test_fft_needs_power_of_two():
    with pytest.raises(ValueError):
        audio.fft(np.zeros(12))


@pytest.mark.parametrize("n", [2, 16, 512])
def test_rfft_matches_numpy(rng, n):
    x = rng.standard_normal((4, n))
    np.testing.assert_allclose(audio.rfft(x), np.fft.rfft(x), atol=1e-9 * n)


def test_ifft_roundtrip_and_parseval(rng):
    x = rng.standard_normal(128) + 1j * rng.standard_normal(128)
    big_x = audio.fft(x)
    np.testing.assert_allclose(audio.ifft(big_x), x, atol=1e-10)
    # Parseval: energy is the same in time and frequency (up to the 1/N convention).
    np.testing.assert_allclose(np.sum(abs(x) ** 2), np.sum(abs(big_x) ** 2) / 128)


def test_hann_window_is_periodic():
    w = audio.hann(8)
    np.testing.assert_allclose(w, 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 8))


def test_frames_shape_and_content():
    x = np.arange(10.0)
    f = audio.frame(x, frame_length=4, hop=3)
    np.testing.assert_array_equal(f, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])


def test_power_spectrum_peak_at_sine_frequency():
    sr, n_fft, f0 = 16000, 512, 1000.0
    t = np.arange(sr) / sr
    p = audio.power_spectrogram(np.sin(2 * np.pi * f0 * t), n_fft=n_fft, hop=320)
    assert p.shape == (49, n_fft // 2 + 1)
    assert np.argmax(p.mean(axis=0)) == round(f0 * n_fft / sr)  # bin 32


def test_mel_scale_roundtrip():
    hz = np.array([0.0, 300.0, 1000.0, 4000.0, 8000.0])
    np.testing.assert_allclose(audio.mel_to_hz(audio.hz_to_mel(hz)), hz, atol=1e-9)
    assert audio.hz_to_mel(1000.0) == pytest.approx(1000.0, rel=2e-3)  # by construction


def test_mel_filterbank_shape_and_triangles():
    fb = audio.mel_filterbank(n_mels=40, n_fft=512, sr=16000, fmin=20, fmax=7600)
    assert fb.shape == (40, 257)
    assert (fb >= 0).all() and (fb.max(axis=1) > 0.5).all() and fb.max() <= 1.0
    peaks = fb.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all()  # centres go up in frequency
    assert fb[:, 0].sum() == 0 and fb[:, -1].sum() == 0  # nothing below fmin / above fmax
    # Each bin between the first and last centre is covered by exactly two overlapping
    # triangles whose weights add up to 1.
    cover = fb[:, peaks[0] + 1 : peaks[-1]].sum(axis=0)
    np.testing.assert_allclose(cover, 1.0, atol=1e-9)


def test_dct_matrix_is_orthonormal_and_matches_scipy(rng):
    d = audio.dct_matrix(40, 40)
    np.testing.assert_allclose(d @ d.T, np.eye(40), atol=1e-12)
    scipy_fft = pytest.importorskip("scipy.fft")
    x = rng.standard_normal((5, 40))
    np.testing.assert_allclose(
        x @ audio.dct_matrix(13, 40).T, scipy_fft.dct(x, type=2, norm="ortho")[:, :13], atol=1e-12
    )


def test_mfcc_shape_dtype_and_batching(rng):
    x = rng.standard_normal((3, 16000)).astype(np.float32) * 0.1
    m = audio.mfcc(x)
    assert m.shape == (3, 20, 49) and m.dtype == np.float32  # (batch, coeffs, frames)
    np.testing.assert_allclose(audio.mfcc(x[1]), m[1], rtol=1e-5, atol=1e-5)


def test_mfcc_matches_numpy_fft_pipeline(rng):
    """Same pipeline with np.fft and scipy's DCT gives the same features."""
    scipy_fft = pytest.importorskip("scipy.fft")
    x = rng.standard_normal(16000) * 0.1
    cfg = audio.MFCCConfig()
    frames = audio.frame(x, cfg.n_fft, cfg.hop) * audio.hann(cfg.n_fft)
    power = np.abs(np.fft.rfft(frames)) ** 2
    fb = audio.mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sr, cfg.fmin, cfg.fmax)
    logmel = np.log(power @ fb.T + cfg.log_eps)
    ref = scipy_fft.dct(logmel, type=2, norm="ortho")[:, : cfg.n_mfcc].T
    np.testing.assert_allclose(audio.mfcc(x, cfg), ref, rtol=1e-4, atol=1e-4)


def test_read_write_wav_roundtrip(tmp_path, rng):
    x = (rng.uniform(-0.5, 0.5, 1600)).astype(np.float32)
    path = tmp_path / "a.wav"
    audio.write_wav(path, x, 16000)
    y, sr = audio.read_wav(path)
    assert sr == 16000 and y.dtype == np.float32
    np.testing.assert_allclose(y, x, atol=1 / 32768 + 1e-7)


def test_fix_length():
    assert audio.fix_length(np.ones(10), 16).tolist() == [1] * 10 + [0] * 6
    assert audio.fix_length(np.arange(20.0), 16).tolist() == list(range(16))
