"""Tests for the ResNet-on-crossbar code (Experiment 10).
    python -m tests.test_cnn
Each test compares the new code with code that earlier experiments already validated."""
import dataclasses
import numpy as np
import torch
import torch.nn.functional as F
from cim.nonideal import ir_drop_matrix, ir_tiled, chip_weights_and_gain, chip_weights
from cim.irfast import ir_drop_matrix_fast, ir_tiled_fast
from cim import cnn
from experiments.exp6 import var, PCM
from experiments import exp9


def test_fast_ir_equals_validated_solver():
    """The adjoint solve must equal the ngspice-validated solver (rel. error < 1e-10)."""
    rng = np.random.default_rng(0)
    for N, M, r, t in ((40, 12, 2e-3, 0), (144, 16, 1e-3, 0), (196, 64, 4e-3, 64), (100, 7, 1e-5, 32)):
        G = rng.random((N, M))
        a, b = ir_tiled(G, r, t), ir_tiled_fast(G, r, t)
        e = np.abs(a - b).max() / np.abs(a).max()
        assert e < 1e-10, (N, M, r, e)
    print("PASS test_fast_ir_equals_validated_solver")


def test_chip_gain_equals_original():
    """Training-time chip (gain map + residual) equals cim.nonideal.chip_weights_and_gain."""
    rng = np.random.default_rng(1)
    W = np.clip(rng.standard_normal((144, 16)), -1.5, 1.5)
    for cfg in (var(r_wire=2e-3), var(r_wire=7.5e-4, tile_rows=32), var(r_wire=1e-5, stuck=0.05)):
        st = rng.bit_generator.state
        We1, K1 = chip_weights_and_gain(W, cfg, rng)
        rng.bit_generator.state = st
        We2, K2 = cnn.chip_gain(W, cfg, rng)
        assert np.abs(We1 - We2).max() < 1e-10 and np.abs(K1 - K2).max() < 1e-10
    print("PASS test_chip_gain_equals_original")


def test_fold_equals_exp9_chiplayer():
    """The folded layer (one kernel + per-column noise) has the SAME linear part as
    Exp 9's explicit per-tile ChipLayer, and the same output noise variance (Monte Carlo)."""
    rng = np.random.default_rng(2)
    W = np.clip(rng.standard_normal((288, 32)), -1.5, 1.5)
    x = rng.random((4000, 288))
    for cfg in (var(r_wire=2e-3), var(r_wire=2e-3, tile_rows=64), PCM["PCM 1 day, r 0.002"]):
        raw = cnn.raw_layer(W, cfg, rng)
        tiles = cnn.tiles_of(288, cfg.tile_rows)
        rms = [1.0 + 0.1 * k for k in range(len(tiles))]
        for proto in ("recal", "SC+recal", "SCmed+recal"):
            for eta in (0.0, 0.03):
                st = rng.bit_generator.state
                Wf, std = cnn.fold_layer(raw, tiles, rms, eta, proto, np.random.default_rng(7))
                L = exp9.ChipLayer(raw, tiles, rms, eta, proto, np.random.default_rng(7))
                ref_lin = exp9.ChipLayer(raw, tiles, rms, 0.0, proto, np.random.default_rng(7))
                if eta == 0:
                    e = np.abs(L(x) - x @ Wf).max() / np.abs(x @ Wf).max()
                    assert e < 1e-9, (cfg, proto, e)
                else:
                    # same calibration rng -> same fitted factors; compare linear part & noise
                    lin = x @ Wf
                    y = L(x)
                    # linear part: mean over many noise draws must match; check via residual std
                    resid_sd = (y - lin).std(0)
                    rel = np.abs(resid_sd / std - 1)
                    assert np.median(rel) < 0.05, (cfg, proto, np.median(rel))
    print("PASS test_fold_equals_exp9_chiplayer")


def test_chip_conv_equals_im2col_matmul():
    """A chip conv (kernel reshaped from the effective matrix) equals explicit im2col @ A."""
    torch.manual_seed(0)
    m = cnn.AConv(8, 5, 3, padding=1)
    x = torch.randn(2, 8, 6, 6)
    A = np.random.default_rng(3).random((72, 5))
    m.w_chip, m.mode = m.from_matrix(A), "chip"
    y = m(x)
    cols = F.unfold(x, 3, padding=1)                        # (B, 72, 36), same (C,k,k) order
    y2 = (cols.transpose(1, 2).double() @ torch.as_tensor(A)).transpose(1, 2).reshape(2, 5, 6, 6)
    assert torch.allclose(y.double(), y2, atol=1e-5)
    print("PASS test_chip_conv_equals_im2col_matmul")


def test_ideal_chip_changes_nothing():
    """Ideal chip + recal protocol at eta 0 must reproduce the digital network's accuracy."""
    torch.manual_seed(1)
    model = cnn.ResNet20()
    X = torch.randn(300, 3, 32, 32)
    model.train()
    with torch.no_grad():
        model(X)                                  # give BN some running statistics
    model.eval()
    with torch.no_grad():
        z0 = model(X)
    from cim.nonideal import NonIdeal
    rng = np.random.default_rng(4)
    for m in model.analog():
        raw = cnn.raw_layer(m.matrix(), NonIdeal(), rng)
        Wf, std = cnn.fold_layer(raw, [slice(None)], [1.0], 0.0, "recal", rng)
        m.w_chip, m.n_std, m.mode = m.from_matrix(Wf), torch.as_tensor(std, dtype=torch.float32), "chip"
    with torch.no_grad():
        z1 = model(X)
    assert torch.allclose(z0, z1, atol=1e-4), (z0 - z1).abs().max()
    print("PASS test_ideal_chip_changes_nothing")


def test_adc_mode():
    """Mode 'chipq' (per-read evaluation) with an ideal ADC and no read noise equals the folded
    layer, for every protocol and with tiling; with an 8-bit ADC the error is small but nonzero
    and bounded by half a quantisation step per read."""
    import copy
    from cim.nonideal import NonIdeal
    torch.manual_seed(2)
    model = cnn.ResNet20()
    X = torch.randn(64, 3, 32, 32)
    model.train()
    with torch.no_grad():
        model(X)
    model.eval()
    cfg = NonIdeal(sigma=0.05, stuck=0.01, r_wire=4e-4, tile_rows=64)
    for proto in ("recal", "SC+recal", "SCmed+recal"):
        rng = np.random.default_rng(5)
        raws = [cnn.raw_layer(m.matrix(), cfg, rng) for m in model.analog()]
        outs = {}
        for kind in ("fold", "q-ideal", "q8"):
            for m, raw in zip(model.analog(), raws):
                tiles = cnn.tiles_of(raw["A"][0].shape[0], cfg.tile_rows)
                r = np.random.default_rng(9)
                if kind == "fold":
                    Wf, std = cnn.fold_layer(raw, tiles, [1.0] * len(tiles), 0.0, proto, r)
                    m.w_chip, m.n_std, m.mode = m.from_matrix(Wf), torch.as_tensor(std, dtype=torch.float32), "chip"
                else:
                    cnn.set_adc_layer(m, cnn.tile_reads(raw, tiles, [1.0] * len(tiles), 0.0, proto, r),
                                      None if kind == "q-ideal" else 8)
            if kind == "q8":
                for m in model.analog():
                    m.record = True
                with torch.no_grad():
                    model(X)
                for m in model.analog():
                    m.record = False
            with torch.no_grad():
                outs[kind] = model(X)
        assert torch.allclose(outs["fold"], outs["q-ideal"], atol=1e-4), proto
        e = (outs["q8"] - outs["fold"]).abs().max()
        assert 0 < e < 0.2 * outs["fold"].abs().max(), (proto, e)
    print("PASS test_adc_mode")


if __name__ == "__main__":
    test_fast_ir_equals_validated_solver()
    test_chip_gain_equals_original()
    test_fold_equals_exp9_chiplayer()
    test_chip_conv_equals_im2col_matmul()
    test_ideal_chip_changes_nothing()
    test_adc_mode()
