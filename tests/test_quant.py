"""Stage 5: BN folding, int8 quantization maths, integer inference, WakeChip export."""

import numpy as np
import pytest

from tinytorch import Tensor, kws, no_grad, quant, wakechip


@pytest.fixture
def net(rng):
    """A small DS-CNN with non-trivial BatchNorm statistics (as if trained)."""
    import tinytorch.nn as nn

    nn.manual_seed(0)
    m = kws.ds_cnn(n_mfcc=8, n_classes=5, width=16, blocks=2)
    for layer in m.modules():
        if isinstance(layer, nn.BatchNorm1d):
            c = layer.num_features
            layer.weight.data[:] = rng.uniform(0.5, 2.0, c)
            layer.bias.data[:] = rng.normal(0, 0.3, c)
            layer.running_mean.data[:] = rng.normal(0, 0.5, c)
            layer.running_var.data[:] = rng.uniform(0.2, 3.0, c)
    return m.eval()


@pytest.fixture
def feats(rng):
    return rng.standard_normal((64, 8, 49)).astype(np.float32)


def test_fold_matches_float_network(net, feats):
    with no_grad():
        ref = net(Tensor(feats)).data
    layers = quant.fold(net)
    assert [lay.kind for lay in layers] == ["conv"] * 5 + ["avgpool", "linear"]
    assert all(lay.relu for lay in layers[:5])
    np.testing.assert_allclose(quant.float_forward(layers, feats)[-1], ref, atol=1e-4)


def test_choose_qparams_represents_zero_exactly():
    for lo, hi in [(-1.0, 3.0), (0.0, 5.0), (0.2, 5.0), (-4.0, -1.0)]:
        qp = quant.choose_qparams(lo, hi)
        assert -128 <= qp.zero_point <= 127
        assert qp.dequantize(qp.quantize(np.array(0.0))) == 0.0
        x = np.linspace(min(lo, 0), max(hi, 0), 101)
        assert np.abs(qp.dequantize(qp.quantize(x)) - x).max() <= qp.scale / 2 + 1e-12


def test_relu_output_uses_full_int8_range():
    qp = quant.choose_qparams(0.0, 6.0)
    assert qp.zero_point == -128 and qp.quantize(np.array(6.0)) == 127


@pytest.mark.parametrize("per_channel", [True, False])
def test_quantize_weights_error_bound(rng, per_channel):
    w = rng.standard_normal((6, 4, 3)) * np.array([0.01, 0.1, 1, 2, 5, 10])[:, None, None]
    q, s = quant.quantize_weights(w, per_channel)
    assert q.dtype == np.int8 and np.abs(q).max() <= 127
    err = np.abs(q * s[:, None, None] - w)
    assert (err <= s[:, None, None] / 2 + 1e-12).all()
    if per_channel:
        assert (np.abs(q).reshape(6, -1).max(axis=1) == 127).all()


def test_per_channel_beats_per_tensor_on_uneven_channels(rng):
    w = rng.standard_normal((8, 16)) * np.logspace(-2, 1, 8)[:, None]
    q_c, s_c = quant.quantize_weights(w, True)
    q_t, s_t = quant.quantize_weights(w, False)
    sq_c = quant.sqnr_db(w, q_c * s_c[:, None])
    sq_t = quant.sqnr_db(w, q_t * s_t[:, None])
    assert sq_c > sq_t + 3 and sq_c > 35


def test_fewer_bits_means_more_noise(rng):
    w = rng.standard_normal((4, 50))
    out = []
    for bits in (8, 6, 4):
        q, s = quant.quantize_weights(w, True, bits)
        out.append(quant.sqnr_db(w, q * s[:, None]))
    assert out[0] > out[1] > out[2]
    assert 9 < out[0] - out[1] < 15  # ~6 dB per bit


def test_quantize_multiplier(rng):
    m = np.concatenate([rng.uniform(1e-5, 0.999, 200), [0.5, 0.25, 1e-3, 1.5, 3.0]])
    m0, shift = quant.quantize_multiplier(m)
    assert m0.dtype == np.int32 and (m0 >= 2**30).all()
    np.testing.assert_allclose(m0 / 2.0**shift, m, rtol=2**-30)


def test_requantize_rounds_half_up_like_exact_integer_maths(rng):
    acc = rng.integers(-(2**20), 2**20, 500)
    m = rng.uniform(1e-4, 0.5, 500)
    m0, shift = quant.quantize_multiplier(m)
    got = quant.requantize(acc, m0, shift, zp=3, lo=-128)
    exact = [
        min(127, max(-128, 3 + ((int(a) * int(k) + (1 << (int(s) - 1))) >> int(s))))
        for a, k, s in zip(acc, m0, shift, strict=True)
    ]
    np.testing.assert_array_equal(got, exact)
    # and it is round(acc * m) whenever we are not exactly on a .5 tie
    approx = np.clip(np.floor(acc * (m0 / 2.0**shift) + 0.5) + 3, -128, 127)
    np.testing.assert_array_equal(got, approx)


def _qmodel(net, feats, method="minmax"):
    layers = quant.fold(net)
    ranges = quant.calibrate(layers, feats, method)
    meta = {
        "mfcc": {"sr": 16000, "n_fft": 512, "hop": 320, "n_mels": 40, "n_mfcc": 8,
                 "fmin": 20.0, "fmax": 7600.0, "log_eps": 1e-6},
        "norm_mean": np.arange(8, dtype=np.float32), "norm_std": np.ones(8, np.float32),
        "input_shape": (8, 49),
    }  # fmt: skip
    return layers, quant.quantize(layers, ranges, meta=meta)


@pytest.mark.parametrize("method", ["minmax", "percentile"])
def test_integer_model_tracks_float_model(net, feats, method):
    layers, qm = _qmodel(net, feats, method)
    fl = quant.float_forward(layers, feats)
    acts = qm.run(qm.quantize_input(feats))
    assert all(a.dtype == np.int8 for a in acts)
    for i, (f, q) in enumerate(zip(fl[1:], acts[1:], strict=True)):
        deq = qm.layers[i].out_q.dequantize(q)
        assert quant.sqnr_db(f, deq) > 20, f"layer {i}"
    agree = (qm.logits(feats).argmax(1) == fl[-1].argmax(1)).mean()
    assert agree > 0.9


def test_integer_avgpool_rounds_like_reference():
    qp = quant.QParams(0.1, -10)
    layer = quant.QLayer("avgpool", qp, qp)
    x = np.array([[[-10, -9, -9, -9], [100, 101, 102, 102]]], dtype=np.int8)
    # sums of (x - zp): 3 -> 0.75 -> 1 ; 445 -> 111.25 -> 111
    np.testing.assert_array_equal(quant._run_layer(layer, x), [[-9, 101]])


def test_wakechip_export_roundtrip(tmp_path, net, feats):
    _, qm = _qmodel(net, feats)
    path = tmp_path / "m.wkch"
    size = wakechip.export(qm, path)
    assert size == path.stat().st_size and size % 4 == 0
    assert path.read_bytes()[:4] == b"WKCH"
    back = wakechip.load(path)
    x_q = qm.quantize_input(feats)
    np.testing.assert_array_equal(back.run(x_q)[-1], qm.run(x_q)[-1])
    assert back.in_q == qm.in_q
    np.testing.assert_allclose(back.meta["norm_mean"].ravel(), np.arange(8))


def test_wakechip_detects_corruption(tmp_path, net, feats):
    _, qm = _qmodel(net, feats)
    path = tmp_path / "m.wkch"
    wakechip.export(qm, path)
    data = bytearray(path.read_bytes())
    data[100] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="CRC"):
        wakechip.load(path)


def _have_cc():
    try:
        wakechip.c_runtime()
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _have_cc(), reason="no C compiler")
def test_c_runtime_is_bit_exact(tmp_path, net, feats):
    _, qm = _qmodel(net, feats)
    path = tmp_path / "m.wkch"
    wakechip.export(qm, path)
    x_q = qm.quantize_input(feats)
    np.testing.assert_array_equal(wakechip.run_c(path.read_bytes(), x_q), qm.run(x_q)[-1])


@pytest.mark.skipif(not _have_cc(), reason="no C compiler")
def test_c_runtime_rejects_bad_files(tmp_path, net, feats):
    _, qm = _qmodel(net, feats)
    path = tmp_path / "m.wkch"
    wakechip.export(qm, path)
    blob = bytearray(path.read_bytes())
    blob[50] ^= 1
    with pytest.raises(ValueError):
        wakechip.run_c(bytes(blob), qm.quantize_input(feats[:1]))
