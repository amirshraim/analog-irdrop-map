"""
spice.py -- independent check of the wire-resistance solver with ngspice.

ngspice is a standard, decades-old open-source circuit simulator (Berkeley SPICE lineage).
It knows nothing about our code: we write the crossbar as a plain netlist of resistors and
voltage sources, ngspice solves it, and we compare with cim.nonideal.ir_drop_matrix.

Same topology as ir_drop_matrix:
  * row i is driven at its LEFT end through one wire segment (r_wire) from a source,
  * row wire: r_wire between neighbouring cells, column wire likewise,
  * column j ends at the BOTTOM in one wire segment to a 0 V ammeter (virtual ground),
  * device (i,j) is a resistor 1/G between row node (i,j) and column node (i,j).
A[i,j] = current into column j's ground with 1 V on row i and 0 V on all other rows.
Units: G normalised (G_MAX = 1 S), r_wire in units of 1/G_MAX = ohms.
"""
import os
import re
import shutil
import subprocess
import tempfile
import numpy as np

NGSPICE = shutil.which("ngspice")


def netlist(G, r_wire, row):
    N, M = G.shape
    L = [f"* crossbar {N}x{M}, r_wire={r_wire}, row {row} driven"]
    for i in range(N):
        L.append(f"VIN{i} src{i} 0 DC {1.0 if i == row else 0.0}")
        L.append(f"RIN{i} src{i} r{i}_0 {r_wire}")
        for j in range(M - 1):
            L.append(f"RR{i}_{j} r{i}_{j} r{i}_{j+1} {r_wire}")
    for j in range(M):
        for i in range(N - 1):
            L.append(f"RC{i}_{j} c{i}_{j} c{i+1}_{j} {r_wire}")
        L.append(f"ROUT{j} c{N-1}_{j} m{j} {r_wire}")
        L.append(f"VM{j} m{j} 0 DC 0")          # ammeter: current = A[row, j]
    for i in range(N):
        for j in range(M):
            g = G[i, j]
            # a 0-conductance device is an open circuit; SPICE needs every node to have
            # a DC path, so use 1e12 ohm (1e-12 S), negligible against G_MAX = 1 S.
            L.append(f"RD{i}_{j} r{i}_{j} c{i}_{j} {1.0 / g if g > 1e-12 else 1e12:.12g}")
    L.append(".options reltol=1e-9 abstol=1e-15 vntol=1e-12")
    L.append(".control")
    L.append("op")
    L.append("print " + " ".join(f"i(vm{j})" for j in range(M)))
    L.append(".endc")
    L.append(".end")
    return "\n".join(L) + "\n"


def spice_matrix(G, r_wire):
    """Effective matrix A computed by ngspice (one operating-point solve per row)."""
    if NGSPICE is None:
        raise RuntimeError("ngspice not installed (apt-get install ngspice)")
    N, M = G.shape
    A = np.zeros((N, M))
    with tempfile.TemporaryDirectory() as d:
        for row in range(N):
            p = os.path.join(d, f"x{row}.cir")
            open(p, "w").write(netlist(G, r_wire, row))
            out = subprocess.run([NGSPICE, "-b", p], capture_output=True, text=True,
                                 timeout=120).stdout
            vals = dict(re.findall(r"i\(vm(\d+)\)\s*=\s*([-+0-9.eE]+)", out))
            if len(vals) != M:
                raise RuntimeError("could not parse ngspice output:\n" + out[-2000:])
            # SPICE reports current flowing INTO the + terminal of VM (from m_j to ground),
            # which is the current leaving the column into ground.
            A[row] = [float(vals[str(j)]) for j in range(M)]
    return A
