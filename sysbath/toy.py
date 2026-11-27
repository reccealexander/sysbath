"""One system qubit (|g> at 0, |e> at nu) coupled through A = X.

Second-order (Fermi golden rule) predictions to check `protocol.channel` against.
First-order amplitude for a transition with energy mismatch delta:
    c = -i alpha ∫ f(t) e^{i delta t} dt = -i alpha f^(delta),
    |f^(delta)|^2 = 2 sqrt(2 pi) sigma exp(-2 sigma^2 delta^2)   (Gaussian f, T -> inf).

Processes per round (ancilla in |a> with probability p_a(w)):
    cool  |e,0> -> |g,1>   mismatch w - nu    (resonant)
    cool  |e,1> -> |g,0>   mismatch w + nu    (counter-rotating)
    heat  |g,1> -> |e,0>   mismatch w - nu    (resonant)
    heat  |g,0> -> |e,1>   mismatch w + nu    (counter-rotating)
"""

from __future__ import annotations

import numpy as np

from .protocol import Params, ancilla_populations

X = np.array([[0, 1], [1, 0]], dtype=complex)


def hamiltonian(nu: float) -> np.ndarray:
    return np.diag([0.0, nu]).astype(complex)


def transition_prob(delta: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    return alpha**2 * 2 * np.sqrt(2 * np.pi) * sigma * np.exp(-2 * sigma**2 * delta**2)


def golden_rule_rates(nu: float, p: Params) -> tuple[float, float]:
    """(Gamma_down, Gamma_up): per-round transition probabilities averaged over w."""
    w, wts = p.omega_grid()
    p0, p1 = ancilla_populations(w, p.beta)
    res = transition_prob(w - nu, p.alpha, p.sigma)
    crt = transition_prob(w + nu, p.alpha, p.sigma)
    down = np.sum(wts * (p0 * res + p1 * crt))
    up = np.sum(wts * (p1 * res + p0 * crt))
    return float(down), float(up)


def predicted_ratio(nu: float, p: Params) -> float:
    """Fixed-point p_e / p_g from detailed balance of the golden-rule rates."""
    down, up = golden_rule_rates(nu, p)
    return up / down


def predicted_gap(nu: float, p: Params) -> float:
    """Slowest mode: coherences decay at half the population rate (T2 = 2 T1)."""
    down, up = golden_rule_rates(nu, p)
    return 0.5 * (down + up)


def large_sigma_gap(p: Params) -> float:
    """sigma -> inf limit of predicted_gap for uniform g: pi alpha^2 / w_max (sigma-independent)."""
    return np.pi * p.alpha**2 / p.omega_max
