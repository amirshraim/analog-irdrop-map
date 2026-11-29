"""Sanity checks for the energy model. Run:  python -m tests.test_energy"""
import numpy as np
from cim.energy import (EnergyParams, adc_energy_j, array_energy_j, n_tiles,
                        analog_energy, digital_energy)
from cim.mlp import train
from cim.data import load
from cim.crossbar import weights_to_conductances


def test_adc_scaling():
    p = EnergyParams()
    assert np.isclose(adc_energy_j(1, 6, p) / adc_energy_j(1, 5, p), 2.0), "one more bit = 2x"
    assert np.isclose(adc_energy_j(10, 4, p), 10 * adc_energy_j(1, 4, p))
    assert np.isclose(adc_energy_j(1, 6, p), 50e-15 * 64)          # hand value: 3.2 pJ


def test_array_energy_hand_value():
    p = EnergyParams()
    W = np.array([[1.0, -1.0], [0.0, 0.5]])          # s=1 -> rowsums (G+ + G-) = [2, 0.5]
    x_ms = np.array([1.0, 0.25])
    G_pos, G_neg, _ = weights_to_conductances(W)
    assert np.allclose((G_pos + G_neg).sum(1), [2.0, 0.5])
    want = 10e-9 * 10e-6 * 0.2 ** 2 * (1.0 * 2.0 + 0.25 * 0.5)     # t*Gon*V^2*sum
    assert np.isclose(array_energy_j(W, x_ms, p), want)
    p2 = EnergyParams(g_on_us=100.0)
    assert np.isclose(array_energy_j(W, x_ms, p2), 10 * want), "linear in G_on"


def test_tiles_and_totals():
    assert n_tiles(64, 0) == 1 and n_tiles(64, 64) == 1 and n_tiles(64, 16) == 4
    assert n_tiles(10, 16) == 1 and n_tiles(65, 16) == 5
    Xtr, Xte, ytr, yte = load()
    m = train(Xtr, ytr, 'clean', epochs=20, seed=0)
    e0 = analog_energy(m, Xte, 6, 0)
    e16 = analog_energy(m, Xte, 6, 16)
    assert np.isclose(e0["total"], e0["array"] + e0["adc"] + e0["dac"] + e0["digital_add"])
    assert e0["digital_add"] == 0 and e16["digital_add"] > 0
    # layer1: 64 cols x 1 tile + layer2: 10 cols x 1 tile = 74 conversions untiled;
    # tiles of 16: (4*64) + (4*10) = 296 conversions
    p = EnergyParams()
    assert np.isclose(e0["adc"], adc_energy_j(74, 6, p))
    assert np.isclose(e16["adc"], adc_energy_j(296, 6, p))
    assert np.isclose(e16["dac"], e0["dac"]) and np.isclose(e16["array"], e0["array"])
    d = digital_energy(m)
    assert d["dram_total"] > d["sram_total"] > d["compute"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
