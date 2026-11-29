"""Spin-chain Hamiltonians and coupling sets for Step 2.

Qubit 0 is the leftmost tensor factor. All matrices are dense (fine for N <= ~8).
"""

from __future__ import annotations

from functools import reduce

import numpy as np

I2 = np.eye(2, dtype=complex)
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def pauli(label: str, site: int, n: int) -> np.ndarray:
    """Single-site Pauli `label` on `site` of an n-qubit register."""
    return reduce(np.kron, [PAULI[label] if k == site else I2 for k in range(n)])


def _bonds(n: int, periodic: bool) -> list[tuple[int, int]]:
    bonds = [(i, i + 1) for i in range(n - 1)]
    if periodic and n > 2:
        bonds.append((n - 1, 0))
    return bonds


def mixed_field_ising(n: int, J: float = 1.0, g: float = 0.9045, h: float = 0.809,
                      periodic: bool = False) -> np.ndarray:
    """H = J Σ Z_i Z_{i+1} + g Σ X_i + h Σ Z_i (non-integrable for g, h != 0).

    Defaults are the parameters of Hahn, Parameswaran & Placke (arXiv:2505.22816).
    """
    d = 2**n
    H = np.zeros((d, d), dtype=complex)
    for i, j in _bonds(n, periodic):
        H += J * pauli("Z", i, n) @ pauli("Z", j, n)
    for i in range(n):
        H += g * pauli("X", i, n) + h * pauli("Z", i, n)
    return H


def tfim(n: int, J: float = 1.0, g: float = 1.5, periodic: bool = False) -> np.ndarray:
    """Transverse-field Ising chain (integrable control; maps to free fermions)."""
    return mixed_field_ising(n, J=J, g=g, h=0.0, periodic=periodic)


def xxz(n: int, Jxy: float = 1.0, Jz: float = 0.5, h: float = 0.0, periodic: bool = False) -> np.ndarray:
    """H = Jxy Σ (X X + Y Y) + Jz Σ Z Z + h Σ Z."""
    d = 2**n
    H = np.zeros((d, d), dtype=complex)
    for i, j in _bonds(n, periodic):
        H += Jxy * (pauli("X", i, n) @ pauli("X", j, n) + pauli("Y", i, n) @ pauli("Y", j, n))
        H += Jz * pauli("Z", i, n) @ pauli("Z", j, n)
    for i in range(n):
        H += h * pauli("Z", i, n)
    return H


def local_paulis(n: int, labels: str = "XYZ") -> list[np.ndarray]:
    """Coupling set {X_i, Y_i, Z_i}: Hermitian, so closed under adjoint."""
    return [pauli(a, i, n) for i in range(n) for a in labels]


def spectral_width(H: np.ndarray) -> float:
    E = np.linalg.eigvalsh(H)
    return float(E[-1] - E[0])


# ---------- further models: XXZ, J1-J2, Hubbard ----------

def j1j2_square(rows: int, cols: int, J1: float = 1.0, J2: float = 0.5, h: float = 0.0) -> np.ndarray:
    """Frustrated Heisenberg model on an open rows x cols cluster: J1 Σ_nn σ·σ + J2 Σ_nnn σ·σ + h Σ Z.
    Qubit index = r * cols + c."""
    n = rows * cols
    idx = lambda r, c: r * cols + c  # noqa: E731
    nn, nnn = [], []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                nn.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < rows:
                nn.append((idx(r, c), idx(r + 1, c)))
            if r + 1 < rows and c + 1 < cols:
                nnn.append((idx(r, c), idx(r + 1, c + 1)))
            if r + 1 < rows and c - 1 >= 0:
                nnn.append((idx(r, c), idx(r + 1, c - 1)))
    d = 2**n
    H = np.zeros((d, d), dtype=complex)
    for J, bonds in ((J1, nn), (J2, nnn)):
        for i, j in bonds:
            for a in "XYZ":
                H += J * pauli(a, i, n) @ pauli(a, j, n)
    for i in range(n):
        H += h * pauli("Z", i, n)
    return H


def fermion_annihilators(n_modes: int) -> list[np.ndarray]:
    """Jordan-Wigner c_m = (Π_{k<m} Z_k) |0><1|_m, with |1> = occupied."""
    lower = np.array([[0, 1], [0, 0]], dtype=complex)
    ops = []
    for m in range(n_modes):
        factors = [PAULI["Z"] if k < m else (lower if k == m else I2) for k in range(n_modes)]
        ops.append(reduce(np.kron, factors))
    return ops


def hubbard_1d(L: int, t: float = 1.0, U: float = 4.0, hz: float = 0.1, periodic: bool = False) -> np.ndarray:
    """Spinful 1D Hubbard chain, mode index 2*i + s (s = 0 up, 1 down), at half filling via mu = U/2,
    with a small Zeeman field hz to split spin degeneracies."""
    c = fermion_annihilators(2 * L)
    num = [ci.conj().T @ ci for ci in c]
    d = 2 ** (2 * L)
    H = np.zeros((d, d), dtype=complex)
    bonds = [(i, i + 1) for i in range(L - 1)] + ([(L - 1, 0)] if periodic and L > 2 else [])
    for i, j in bonds:
        for s in (0, 1):
            hop = c[2 * i + s].conj().T @ c[2 * j + s]
            H += -t * (hop + hop.conj().T)
    for i in range(L):
        H += U * num[2 * i] @ num[2 * i + 1] - (U / 2) * (num[2 * i] + num[2 * i + 1])
        H += hz * (num[2 * i] - num[2 * i + 1])
    return H


def fermion_couplings(L: int) -> list[np.ndarray]:
    """Coupling set {c_m, c_m^†}: closed under adjoint."""
    c = fermion_annihilators(2 * L)
    return c + [ci.conj().T for ci in c]
