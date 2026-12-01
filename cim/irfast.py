"""
irfast.py -- the same exact IR-drop solve as cim.nonideal.ir_drop_matrix, but with M
right-hand sides instead of N (adjoint / reciprocity trick), so large layers fit in memory.

Why it is exact, not an approximation. The crossbar is a linear resistor network. Its nodal
matrix K (devices + wire segments + driver and ground conductances) is symmetric. The
original solver computes, for each input row i, X_i = K^-1 (g e_left(i)) and reads the
current into column j's ground: A_ij = g * X_i[bottom(j)] = g^2 * e_bottom(j)^T K^-1 e_left(i).
Because K is symmetric, this equals g^2 * e_left(i)^T K^-1 e_bottom(j): we can solve once
per COLUMN (M solves) instead of once per row (N solves). For a 576 x 64 layer this means
64 solves instead of 576 and an output block of 73k x 64 instead of 73k x 576.
tests/test_irfast.py checks equality with the ngspice-validated solver.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def ir_drop_matrix_fast(G, r_wire, r_driver=None):
    """r_driver: resistance of each row driver (normalised like r_wire); None = one wire
    segment (the original, ngspice-validated model)."""
    if r_wire <= 1e-12 and r_driver is None:
        return G.copy()
    N, M = G.shape
    g = 1.0 / r_wire
    g_in = g if r_driver is None else 1.0 / r_driver
    n = N * M
    ridx = np.arange(n).reshape(N, M)
    cidx = n + ridx
    diag = np.zeros(2 * n)
    rows, cols, vals = [], [], []

    def couple(a, b, c):
        np.add.at(diag, a, c)
        np.add.at(diag, b, c)
        rows.extend([a, b]); cols.extend([b, a]); vals.extend([-c, -c])

    couple(ridx.ravel(), cidx.ravel(), G.ravel())
    couple(ridx[:, :-1].ravel(), ridx[:, 1:].ravel(), np.full(N * (M - 1), g))
    couple(cidx[:-1, :].ravel(), cidx[1:, :].ravel(), np.full((N - 1) * M, g))
    diag[ridx[:, 0]] += g_in
    diag[cidx[-1, :]] += g
    I = np.concatenate(rows + [np.arange(2 * n)])
    J = np.concatenate(cols + [np.arange(2 * n)])
    V = np.concatenate(vals + [diag])
    K = coo_matrix((V, (I, J)), shape=(2 * n, 2 * n)).tocsc()
    B = np.zeros((2 * n, M))
    B[cidx[-1, np.arange(M)], np.arange(M)] = g     # unit 'source' at column j's ground node
    Y = splu(K).solve(B)
    return g_in * Y[ridx[:, 0], :]                  # (N x M)


def ir_tiled_fast(G, r_wire, tile_rows, r_driver=None):
    if tile_rows <= 0 or tile_rows >= G.shape[0]:
        return ir_drop_matrix_fast(G, r_wire, r_driver)
    return np.vstack([ir_drop_matrix_fast(G[i:i + tile_rows], r_wire, r_driver)
                      for i in range(0, G.shape[0], tile_rows)])
