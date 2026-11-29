"""Circuit-level version of the Hahn, Parameswaran & Placke scheme (arXiv:2505.22816), for comparison with the protocol.

One cycle, as in their Eqs. 16-19:
  * one ancilla per coupling operator A_a (all 3N single-site Paulis), all starting in |0>;
  * no ancilla Hamiltonian (H_B = 0) -- energy selectivity comes only from the complex pulse;
  * evolve for t in [-T/2, T/2] (T = 6 sigma) under
        H(t) = H + J Σ_a [ f(t) |0><1|_a + f*(t) |1><0|_a ] ⊗ A_a,
        f(t) = sqrt(2/(pi sigma^2)) exp[-(2/sigma^2)(t + i beta/4)^2];
  * reset every ancilla (trace out).
To second order in J this gives jump operators L_a = ∫ f*(t) A_a(t) dt with matrix elements
A_ij exp(-beta nu/4 - sigma^2 nu^2/8), nu = E_i - E_j: the fixed-centre filter of `lindblad.kms_filter`.
(The sign of the imaginary shift is chosen so that energy-lowering jumps are favoured; with their Fourier
convention the same physics is written with t - i beta/4.) No "rewinding" step is applied; they found
accuracy improves without it.

The channel is computed exactly by propagating the 2^N inputs |j>|0...0> through the full (N + 3N)-qubit
evolution, so N <= 4 (16 qubits) is practical. Each Hermitian coupling term is J|f| A ⊗ P_phi with
P_phi = [[0, e^{i phi}], [e^{-i phi}, 0]], f = |f| e^{i phi}, so exp(-i theta A⊗P) = cos(theta) - i sin(theta) A⊗P.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from . import models


def pulse(t: np.ndarray, sigma: float, beta: float) -> np.ndarray:
    return np.sqrt(2 / (np.pi * sigma**2)) * np.exp(-(2 / sigma**2) * (t + 1j * beta / 4) ** 2)


def channel(H: np.ndarray, n: int, sigma: float, beta: float, J: float, tau: float = 0.05,
            T_over_sigma: float = 6.0, labels: str = "XYZ") -> np.ndarray:
    """Superoperator (d^2 x d^2, row-major vec) of one cycle of the multi-ancilla scheme."""
    couplings = [(models.pauli(a, i, n), a, i) for i in range(n) for a in labels]
    nb = len(couplings)
    d = 2**n
    T = T_over_sigma * sigma
    M = int(np.ceil(T / tau))
    t_mid = (np.arange(M) + 0.5) * tau - T / 2
    f = pulse(t_mid, sigma, beta)
    U = expm(-1j * H * tau)

    # state: (inputs j, system index, ancilla_0, ..., ancilla_{nb-1})
    psi = np.zeros((d, d) + (2,) * nb, dtype=complex)
    for j in range(d):
        psi[(j, j) + (0,) * nb] = 1.0

    def couple(psi, a, theta, phi):
        A = couplings[a][0]
        ax = 2 + a
        # P on ancilla a: P|0> = e^{-i phi}|1>, P|1> = e^{i phi}|0>
        flipped = np.flip(psi, axis=ax)
        shape = [1] * psi.ndim
        shape[ax] = 2
        ph = np.array([np.exp(1j * phi), np.exp(-1j * phi)]).reshape(shape)
        Ppsi = flipped * ph
        APpsi = np.matmul(A, Ppsi.reshape(d, d, -1)).reshape(psi.shape)
        return np.cos(theta) * psi - 1j * np.sin(theta) * APpsi

    for fm in f:
        theta, phi = J * abs(fm) * tau / 2, np.angle(fm)
        for a in range(nb):  # half step, forward order
            psi = couple(psi, a, theta, phi)
        psi = np.matmul(U, psi.reshape(d, d, -1)).reshape(psi.shape)
        for a in reversed(range(nb)):  # half step, reverse order (symmetric splitting)
            psi = couple(psi, a, theta, phi)

    out = psi.reshape(d, d, -1)  # (j, system, ancillas)
    # Phi(|j><k|) = Tr_anc |psi_j><psi_k|
    phi_jk = np.einsum("jan,kbn->jkab", out, out.conj())
    return phi_jk.transpose(2, 3, 0, 1).reshape(d * d, d * d)  # rows (a,b), cols (j,k)
