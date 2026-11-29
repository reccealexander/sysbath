"""Fast engine: the protocol's effective dynamics to second order in alpha.

Derivation (interaction picture w.r.t. H + H_E on [-T, T], ancilla diagonal):

    one round = U_S(T) ∘ exp(alpha^2 L) ∘ U_S(T) + O(alpha^4),     U_S(T) = e^{-iHT}

(Ding, Zhan, Preskill & Lin, Thm. 4), with

    L(rho) = E_{A, w} [ p0(w) D[L_+](rho) + p1(w) D[L_-](rho) - i [p0 K_+ + p1 K_-, rho] ]

where, in the eigenbasis of H (E_i, Bohr frequencies w_ij = E_i - E_j),

    (L_+)_ij = A_ij      fhat(w_ij + w)    ancilla |0> -> |1>, absorbs w (cooling)
    (L_-)_ij = (A^†)_ij  fhat(w_ij - w)    ancilla |1> -> |0>, emits w   (heating)
    fhat(x)  = ∫_{-T}^{T} f(t) e^{ixt} dt  (real, because f is real and even)

D[L] rho = L rho L^† - ½{L^†L, rho}, and K_± are the Lamb-shift Hamiltonians
(not implemented yet: `lamb_shift=False` gives the dissipator only).

The w-average is linear, so it is done once per pair of Bohr frequencies:
    Gamma(a, b) = Σ_k wt_k p(w_k) fhat(a ± w_k) fhat(b ± w_k)
which turns the whole generator into a few dense matrix products.

Superoperators use the same row-major convention as protocol.py.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.special import wofz

from .protocol import Params, ancilla_populations


def filter_ft(x: np.ndarray, sigma: float, T: float) -> np.ndarray:
    """∫_{-T}^{T} f(t) e^{ixt} dt for f(t) = (2 pi)^(-1/4) sigma^(-1/2) exp(-t^2 / 4 sigma^2).

    Closed form: C [e^{-v^2} Re erf(u + iv)], u = T/(2 sigma), v = sigma x, written with the
    Faddeeva function w(z) so it stays finite for large |v|:
        e^{-v^2} erf(u + iv) = e^{-v^2} - e^{-u^2 - 2iuv} w(-v + iu).
    """
    x = np.asarray(x, dtype=float)
    u, v = T / (2 * sigma), sigma * x
    C = (2 * np.pi) ** -0.25 * sigma**-0.5 * 2 * sigma * np.sqrt(np.pi)
    return C * (np.exp(-(v**2)) - np.real(np.exp(-(u**2) - 2j * u * v) * wofz(-v + 1j * u)))


def _gamma(bohr: np.ndarray, omegas: np.ndarray, coef: np.ndarray, sign: int, p: Params) -> np.ndarray:
    """Gamma[i,j,k,l] = Σ_w coef(w) fhat(bohr_ij + sign*w) fhat(bohr_kl + sign*w).

    Independent of the coupling operator, so it is computed once per generator."""
    d = bohr.shape[0]
    phi = filter_ft(bohr.reshape(-1, 1) + sign * omegas.reshape(1, -1), p.sigma, p.T)  # (d^2, n_w)
    return ((phi * coef) @ phi.T).reshape(d, d, d, d)


def _dissipator(jumps: list[np.ndarray], gamma: np.ndarray) -> np.ndarray:
    """Σ over jump templates J (eigenbasis) of the w-integrated D[L], with L(w)_ij = J_ij fhat(...).

    gain:  Σ_J Σ_w c L ⊗ conj(L)  ->  [(i,k),(j,l)] = Σ_J J_ij conj(J_kl) Gamma[i,j,k,l]
    loss:  -½ {Σ L^†L, ·}, with (Σ L^†L)_jl = Σ_J Σ_i conj(J_ij) J_il Gamma[i,j,i,l]
    """
    d = gamma.shape[0]
    C = np.zeros((d, d, d, d), dtype=complex)
    LdL = np.zeros((d, d), dtype=complex)
    for J in jumps:
        C += J[:, :, None, None] * J.conj()[None, None, :, :]
        LdL += np.einsum("ij,il,ijil->jl", J.conj(), J, gamma)
    gain = (C * gamma).transpose(0, 2, 1, 3).reshape(d * d, d * d)  # rows (i,k), cols (j,l)
    I = np.eye(d)
    return gain - 0.5 * (np.kron(LdL, I) + np.kron(I, LdL.T))


def generator(H: np.ndarray, ops: list[np.ndarray], p: Params, lamb_shift: bool = False,
              basis: str = "computational") -> np.ndarray:
    """Effective Lindbladian L (d^2 x d^2), averaged over couplings and w."""
    if lamb_shift:
        raise NotImplementedError("Lamb shift not implemented (negligible for the models tested; see README)")
    d = H.shape[0]
    E, V = np.linalg.eigh(H)
    bohr = E[:, None] - E[None, :]
    omegas, wts = p.omega_grid()
    p0, p1 = ancilla_populations(omegas, p.beta)

    Aeigs = [V.conj().T @ A @ V for A in ops]
    Lsup = _dissipator(Aeigs, _gamma(bohr, omegas, wts * p0, +1, p))  # L_+ = A fhat(w_ij + w)
    if p1.any():
        Lsup += _dissipator([A.conj().T for A in Aeigs], _gamma(bohr, omegas, wts * p1, -1, p))
    Lsup /= len(ops)

    if basis == "eigen":
        return Lsup
    W = np.kron(V, V.conj())  # vec(V rho V^†) = (V ⊗ conj V) vec(rho)
    return W @ Lsup @ W.conj().T


def channel(H: np.ndarray, ops: list[np.ndarray], p: Params, lamb_shift: bool = False,
            exponentiate: bool = True) -> np.ndarray:
    """One round to O(alpha^2): U_S(T) exp(alpha^2 L) U_S(T), as a superoperator.

    exponentiate=False uses 1 + alpha^2 L instead of the exponential; the difference is
    O(alpha^4), the same order as the approximation itself, and it is much cheaper at N >= 6.
    """
    d = H.shape[0]
    E, V = np.linalg.eigh(H)
    L = generator(H, ops, p, lamb_shift=lamb_shift, basis="eigen")
    phase = np.exp(-1j * (E[:, None] - E[None, :]) * p.T).reshape(-1)  # U_S(T) in the eigenbasis
    step = expm(p.alpha**2 * L) if exponentiate else np.eye(d * d) + p.alpha**2 * L
    S = phase[:, None] * step * phase[None, :]
    W = np.kron(V, V.conj())
    return W @ S @ W.conj().T


def kms_filter(x: np.ndarray, sigma: float, beta: float, normalization: str = "hahn") -> np.ndarray:
    """Fixed-centre Gaussian filter of Hahn, Parameswaran & Placke (arXiv:2505.22816, Eq. 14a/25).

    Their envelope f(t) = sqrt(2/(pi sigma^2)) exp[-(2/sigma^2)(t - i beta/4)^2] has the Fourier
    transform exp(beta nu/4) exp(-sigma^2 nu^2/8). We write it for an energy change x = E_final - E_initial,
    so that transitions which lower the energy are favoured:
        fhat(x) = exp(-beta x/4 - sigma^2 x^2/8),   rate(x)/rate(-x) = exp(-beta x)  (detailed balance).
    The centre sits at x* = -beta/sigma^2 and the width is ~2/sigma: there is no bath frequency to sweep it.

    normalization="hahn": their convention (peak ~1, independent of sigma).
    normalization="matched": rescaled so that ∫|fhat|^2 dx = 2 pi, the same total weight as the
    protocol's unit-norm envelope (Parseval), to rule out a normalisation artefact.
    """
    out = np.exp(-beta * x / 4 - sigma**2 * x**2 / 8)
    if normalization == "matched":
        out = out * np.sqrt(sigma * np.sqrt(np.pi) * np.exp(-(beta**2) / (4 * sigma**2)))
    return out


def kms_generator(H: np.ndarray, ops: list[np.ndarray], sigma: float, beta: float,
                  normalization: str = "hahn", basis: str = "computational") -> np.ndarray:
    """Dissipative part of the Hahn-type Lindbladian: jumps L_a = Σ_ij A_ij fhat(E_i - E_j) |i><j|,
    averaged over the coupling set (same normalisation over couplings as `generator`)."""
    d = H.shape[0]
    E, V = np.linalg.eigh(H)
    bohr = E[:, None] - E[None, :]
    phi = kms_filter(bohr, sigma, beta, normalization).reshape(-1)
    gamma = np.outer(phi, phi).reshape(d, d, d, d)
    Lsup = _dissipator([V.conj().T @ A @ V for A in ops], gamma) / len(ops)
    if basis == "eigen":
        return Lsup
    W = np.kron(V, V.conj())
    return W @ Lsup @ W.conj().T
