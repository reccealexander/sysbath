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
