"""Single-ancilla system-bath protocol of Ding, Zhan, Preskill & Lin
(arXiv:2508.05703, Nature Physics 2026).

One round:
  1. draw a coupling A from the set `ops` and a bath frequency w from g(w);
  2. prepare the ancilla in rho_E ∝ exp(-beta H_E), H_E = -w Z/2
     (beta = inf gives |0><0|);
  3. evolve on [-T, T] under
         H_alpha(t) = H + H_E + alpha f(t) (A ⊗ B + A^dag ⊗ B^dag),  B = |1><0|,
     with Gaussian envelope f(t) = (2 pi)^(-1/4) sigma^(-1/2) exp(-t^2 / 4 sigma^2);
  4. trace out the ancilla.

The channel is averaged exactly over the coupling set and over w (midpoint
quadrature on a uniform g on [0, w_max]) and returned as a superoperator,
so fixed points and spectral gaps come from linear algebra, not sampling.

Conventions: tensor order is system ⊗ ancilla. Density matrices are
vectorised row-major, so vec(K rho K^dag) = (K ⊗ conj(K)) vec(rho).
Time evolution uses the symmetric Trotter step of the paper (Eqs. 4-5):
    W(tau/2) · exp(-i (H + H_E) tau) · W(tau/2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

B_E = np.array([[0, 0], [1, 0]], dtype=complex)  # |1><0|


@dataclass(frozen=True)
class Params:
    alpha: float  # coupling strength
    sigma: float  # envelope width (time); energy resolution ~ 1/sigma
    beta: float  # inverse temperature; np.inf for ground-state preparation
    omega_max: float  # g(w) uniform on [0, omega_max]
    T_over_sigma: float = 5.0  # evolve on [-T, T] with T = T_over_sigma * sigma
    tau: float = 0.05  # Trotter step
    n_omega: int | None = None  # quadrature points; default resolves the filter
    omega_fixed: float | None = None  # if set, g = delta(w - omega_fixed) (negative control)

    @property
    def T(self) -> float:
        return self.T_over_sigma * self.sigma

    def omega_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Midpoint nodes and weights for uniform g on [0, omega_max]."""
        if self.omega_fixed is not None:
            return np.array([self.omega_fixed]), np.array([1.0])
        # filter |f^(d)|^2 has std 1/(2 sigma); keep >= ~10 nodes per std
        n = self.n_omega or max(200, int(np.ceil(20 * self.sigma * self.omega_max)))
        w = (np.arange(n) + 0.5) * self.omega_max / n
        return w, np.full(n, 1.0 / n)


def envelope(t: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian envelope normalised so that ∫ f(t)^2 dt = 1."""
    return (2 * np.pi) ** -0.25 * sigma**-0.5 * np.exp(-(t**2) / (4 * sigma**2))


def ancilla_populations(omegas: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """(p0, p1) of rho_E ∝ exp(beta w Z / 2) for each w."""
    if np.isinf(beta):
        return np.ones_like(omegas), np.zeros_like(omegas)
    p1 = 1.0 / (1.0 + np.exp(beta * omegas))
    return 1.0 - p1, p1


def round_unitaries(H: np.ndarray, A: np.ndarray, omegas: np.ndarray, p: Params) -> np.ndarray:
    """System+ancilla unitary of one round for each w, shape (n_omega, 2d, 2d)."""
    d = H.shape[0]
    D = 2 * d
    M = int(np.ceil(2 * p.T / p.tau))

    # free part exp(-i (H ⊗ I + I ⊗ H_E) tau), diagonal in (eigvecs of H) ⊗ Z basis
    E, V = np.linalg.eigh(H)
    Vfull = np.kron(V, np.eye(2))
    z = np.array([1.0, -1.0])
    # energies: E_s - w z_a / 2, for each w -> shape (n_omega, D)
    lev = (E[:, None] - 0.5 * omegas[:, None, None] * z[None, None, :]).reshape(len(omegas), D)
    U0 = np.einsum("ij,wj,kj->wik", Vfull, np.exp(-1j * p.tau * lev), Vfull.conj())

    # coupling W_m(tau/2) = exp(-i alpha f_m Hc tau/2), Hc Hermitian and w-independent
    Hc = np.kron(A, B_E)
    Hc = Hc + Hc.conj().T
    lam, Vc = np.linalg.eigh(Hc)
    t_mid = (np.arange(M) + 0.5) * p.tau - p.T
    f = envelope(t_mid, p.sigma)

    U = np.broadcast_to(np.eye(D, dtype=complex), (len(omegas), D, D)).copy()
    for fm in f:
        W = (Vc * np.exp(-0.5j * p.alpha * fm * p.tau * lam)) @ Vc.conj().T
        U = W @ (U0 @ (W @ U))
    return U


def channel(H: np.ndarray, ops: list[np.ndarray], p: Params) -> np.ndarray:
    """Superoperator (d^2 x d^2) of one round, averaged over ops and w.

    `ops` should be closed under adjoint (the paper also includes -A, which
    gives the identical channel and is therefore omitted here).
    """
    d = H.shape[0]
    omegas, wts = p.omega_grid()
    p0, p1 = ancilla_populations(omegas, p.beta)
    S = np.zeros((d * d, d * d), dtype=complex)
    for A in ops:
        U4 = round_unitaries(H, A, omegas, p).reshape(len(omegas), d, 2, d, 2)
        for a, pa in ((0, p0), (1, p1)):  # initial ancilla state
            if not pa.any():
                continue
            for b in (0, 1):  # final ancilla state (traced out)
                K = U4[:, :, b, :, a]
                S += np.einsum("w,wik,wjl->ijkl", wts * pa, K, K.conj()).reshape(d * d, d * d)
    return S / len(ops)


# ---------- analysis ----------

def fixed_point(S: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(S)
    k = np.argmin(np.abs(vals - 1))
    d = int(round(np.sqrt(S.shape[0])))
    rho = vecs[:, k].reshape(d, d)
    rho = rho / np.trace(rho)
    return 0.5 * (rho + rho.conj().T)


def spectral_gap(S: np.ndarray) -> float:
    """1 - |second-largest eigenvalue|: per-round relaxation rate of the slowest mode."""
    mags = np.sort(np.abs(np.linalg.eigvals(S)))[::-1]
    return 1.0 - mags[1]


def gibbs(H: np.ndarray, beta: float) -> np.ndarray:
    E, V = np.linalg.eigh(H)
    if np.isinf(beta):
        w = (E == E.min()).astype(float)
    else:
        w = np.exp(-beta * (E - E.min()))
    w /= w.sum()
    return (V * w) @ V.conj().T


def trace_distance(r1: np.ndarray, r2: np.ndarray) -> float:
    return 0.5 * np.abs(np.linalg.eigvalsh(r1 - r2)).sum()
