"""Step 2, checkpoint 1: fast effective-Lindbladian engine (dissipator only) vs exact engine."""

import numpy as np
import pytest
from scipy.integrate import quad

from sysbath import lindblad, models, protocol, toy
from sysbath.protocol import Params, fixed_point, spectral_gap, trace_distance


@pytest.mark.parametrize("sigma,T", [(1.0, 5.0), (4.0, 20.0), (2.0, 6.0)])
@pytest.mark.parametrize("x", [0.0, 0.3, 1.0, 2.5, 6.0])
def test_filter_transform_matches_quadrature(sigma, T, x):
    q = quad(lambda t: protocol.envelope(t, sigma) * np.cos(x * t), -T, T, limit=400, epsabs=1e-14)[0]
    assert lindblad.filter_ft(x, sigma, T) == pytest.approx(q, abs=1e-12)


def test_generator_is_trace_preserving():
    H, ops = models.mixed_field_ising(2), models.local_paulis(2)
    L = lindblad.generator(H, ops, Params(alpha=0.05, sigma=2.0, beta=1.0, omega_max=5.0))
    assert np.allclose(np.eye(4).reshape(-1) @ L, 0, atol=1e-12)


def test_toy_matches_golden_rule():
    p = Params(alpha=0.05, sigma=4.0, beta=1.0, omega_max=2.0)
    rho = fixed_point(lindblad.channel(toy.hamiltonian(1.0), [toy.X], p))
    # toy.py uses the T -> inf filter; the fast engine includes the cutoff exactly
    assert rho[1, 1].real / rho[0, 0].real == pytest.approx(toy.predicted_ratio(1.0, p), rel=1e-4)


def _engines(n, alpha, sigma, beta=1.0):
    H, ops = models.mixed_field_ising(n), models.local_paulis(n)
    p = Params(alpha=alpha, sigma=sigma, beta=beta, omega_max=models.spectral_width(H))
    return protocol.channel(H, ops, p), lindblad.channel(H, ops, p)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_ising_n2_fast_matches_exact(sigma):
    Se, Sf = _engines(2, 0.05, sigma)
    assert trace_distance(fixed_point(Se), fixed_point(Sf)) < 1e-4
    assert spectral_gap(Sf) == pytest.approx(spectral_gap(Se), rel=1e-3)


def test_discrepancy_is_higher_order_in_alpha():
    # one round = U e^{a^2 L} U + O(a^4), so the fixed points differ by O(a^2)
    d = [trace_distance(*map(fixed_point, _engines(2, a, 4.0))) for a in (0.05, 0.025)]
    assert d[0] / d[1] == pytest.approx(4.0, rel=0.15)
