"""Independent check: our Kirchhoff solver vs ngspice (a standard circuit simulator).
    python -m tests.test_spice        (needs: apt-get install ngspice)
Tolerance 1e-6 absolute on A (G_MAX = 1); ngspice prints ~7 significant digits."""
import numpy as np
from cim.nonideal import ir_drop_matrix
from cim import spice

CASES = [  # (rows, cols, r_wire, fraction of G=0 devices)
    (4, 3, 0.05, 0.2),      # tiny, very resistive wires
    (8, 8, 0.01, 0.2),
    (16, 12, 0.005, 0.2),   # non-square
    (32, 32, 0.01, 0.0),    # bigger, all devices on
    (32, 8, 0.03, 0.5),     # beyond the trained range of Exp 3, half the devices off
]


def test_ir_solver_matches_spice():
    rng = np.random.default_rng(123)
    worst = 0.0
    for N, M, r, off in CASES:
        G = rng.random((N, M))
        G[rng.random((N, M)) < off] = 0.0
        d = np.abs(ir_drop_matrix(G, r) - spice.spice_matrix(G, r)).max()
        worst = max(worst, d)
        assert d < 1e-6, (N, M, r, d)
        print(f"   {N}x{M} r={r}: max |ours - ngspice| = {d:.1e}")
    print(f"PASS test_ir_solver_matches_spice (worst {worst:.1e})")


if __name__ == "__main__":
    if spice.NGSPICE is None:
        print("SKIP: ngspice not installed")
    else:
        test_ir_solver_matches_spice()
