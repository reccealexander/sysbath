"""Convergence diagnostics used in Step 3."""

import numpy as np

from sysbath import analysis, lindblad, models, protocol
from sysbath.protocol import Params


def _setup():
    H, ops = models.mixed_field_ising(2), models.local_paulis(2)
    p = Params(alpha=0.1, sigma=2.0, beta=1.0, omega_max=models.spectral_width(H))
    return H, lindblad.channel(H, ops, p)


def test_fixed_point_solve_matches_eigenvector():
    _, S = _setup()
    assert protocol.trace_distance(analysis.fixed_point(S), protocol.fixed_point(S)) < 1e-10


def test_mixing_rounds_matches_brute_force():
    H, S = _setup()
    rho = analysis.fixed_point(S)
    starts = analysis.starting_states(H)
    vec = np.stack([r.reshape(-1) for r in starts.values()], axis=1)
    k = 0
    while max(protocol.trace_distance(vec[:, j].reshape(4, 4), rho) for j in range(vec.shape[1])) > 0.01:
        vec, k = S @ vec, k + 1
    assert analysis.mixing_rounds(S, rho, starts, eps=0.01) == k


def test_mixing_rounds_consistent_with_gap():
    H, S = _setup()
    rounds = analysis.mixing_rounds(S, analysis.fixed_point(S), analysis.starting_states(H), eps=0.01)
    # ln(1/eps)/gap is the usual estimate; allow an O(1) prefactor
    est = np.log(100) / analysis.spectral_gap(S)
    assert 0.3 * est < rounds < 3 * est
