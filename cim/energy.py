"""
energy.py -- an explicit, parameterised energy model for ONE inference of the MLP.

EVERY number here is an ASSUMPTION, listed in EnergyParams. Change them and rerun:
conclusions that survive a wide range of these numbers are worth believing, the rest
are not. Nothing here was measured on a chip.

Analog side (per inference):
    array   : each cell dissipates V^2 * G * t while it is read.
              E_array = t_read * G_on * V_read^2 * sum_i E[x_i^2] * (sum_j G+_ij + G-_ij)
              -> depends on the TRAINED weights' conductance (clipping raises it).
    ADC     : Walden figure of merit, E = FOM * 2^bits per conversion.
              One conversion per column per tile (differential pair subtracted
              in analog first). Tiling multiplies the number of conversions.
    DAC     : one conversion per row per layer (shared by that row's tiles).
    digital : adding the partial sums of tiles.
Not modelled: leakage / static power, clocking & control, wire charging energy,
data movement of activations, write energy, ADC reference/bias power, area.

Digital reference: 8-bit integer MACs + fetching the weights from SRAM or DRAM.
"""
from dataclasses import dataclass
import numpy as np
from .crossbar import weights_to_conductances


@dataclass(frozen=True)
class EnergyParams:
    # --- analog (ASSUMED; typical CiM-class values, wide uncertainty) ---
    adc_fom_fj: float = 50.0     # fJ per conversion-step (Walden). State of the art
                                 # is lower (~5-20), many CiM ADCs are higher.
    dac_fom_fj: float = 50.0
    dac_bits: int = 6
    v_read: float = 0.2          # V
    g_on_us: float = 10.0        # microsiemens (R_on = 100 kOhm)
    t_read_ns: float = 10.0      # integration window
    add_pj: float = 0.05         # digital add of one partial sum
    # --- digital reference (45 nm, 0.9 V, Horowitz ISSCC 2014, Fig. 1.1.9) ---
    # Checked 2026-11-29 (research/energy_check.md): 8b add 0.03 / 8b mult 0.2 match a
    # third-party transcription of the figure (secondhand; the figure is an image).
    # SRAM and DRAM rows NOT verified; the paper's text gives DRAM access as "1 to 2nJ".
    mac8_pj: float = 0.23        # 8-bit multiply (0.2) + add (0.03)
    sram_pj_per_byte: float = 1.25   # 5 pJ per 32-bit read, 8 KB SRAM
    dram_pj_per_byte: float = 160.0  # 640 pJ per 32-bit DRAM access


def adc_energy_j(n_conversions, bits, p):
    return n_conversions * p.adc_fom_fj * 1e-15 * 2 ** bits


def array_energy_j(W, x_ms, p):
    """W: weight matrix (rows=inputs). x_ms: E[(x_i/x_scale)^2] per row, in [0,1]."""
    G_pos, G_neg, _ = weights_to_conductances(W)
    rowsum = (G_pos + G_neg).sum(1)
    return float(p.t_read_ns * 1e-9 * p.g_on_us * 1e-6 * p.v_read ** 2 * np.sum(x_ms * rowsum))


def n_tiles(rows, tile_rows):
    return 1 if tile_rows <= 0 or tile_rows >= rows else -(-rows // tile_rows)


def analog_energy(model, X, adc_bits, tile_rows, p=EnergyParams()):
    """Energy (joules) of one inference on the analog chip, with breakdown."""
    z1 = X @ model.W1
    a1 = np.maximum(z1 + model.b1, 0)
    parts = {"array": 0.0, "adc": 0.0, "dac": 0.0, "digital_add": 0.0}
    for x, W in ((X, model.W1), (a1, model.W2)):
        rows, cols = W.shape
        scale = np.percentile(np.abs(x), 99.9) or 1.0
        x_ms = np.mean(np.minimum(np.abs(x) / scale, 1.0) ** 2, axis=0)
        t = n_tiles(rows, tile_rows)
        parts["array"] += array_energy_j(W, x_ms, p)
        parts["adc"] += adc_energy_j(t * cols, adc_bits, p)
        parts["dac"] += rows * p.dac_fom_fj * 1e-15 * 2 ** p.dac_bits
        parts["digital_add"] += (t - 1) * cols * p.add_pj * 1e-12
    parts["total"] = sum(parts.values())
    return parts


def digital_energy(model, p=EnergyParams()):
    """Energy (joules) of one 8-bit digital inference; weights from SRAM / DRAM."""
    macs = model.W1.size + model.W2.size
    compute = macs * p.mac8_pj * 1e-12
    return {"compute": compute,
            "sram_total": compute + macs * p.sram_pj_per_byte * 1e-12,
            "dram_total": compute + macs * p.dram_pj_per_byte * 1e-12}
