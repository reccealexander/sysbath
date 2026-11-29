"""Generator helpers, multi-tolerance mixing, and the Hahn-type fixed-centre filter."""

import numpy as np
import pytest
from scipy.integrate import quad

from sysbath import analysis, lindblad, models
from sysbath.protocol import Params, gibbs, trace_distance


def test_kms_filter_detailed_balance():
    x = np.linspace(-3, 3, 13)
    for beta in (0.5, 1.0, 2.0):
        r = lindblad.kms_filter(x, 2.0, beta) ** 2
        assert np.allclose(r / r[::-1], np.exp(-beta * x))


def test_matched_normalisation_has_unit_envelope_weight():
    w = quad(lambda x: lindblad.kms_filter(np.array(x), 3.0, 1.0, "matched") ** 2, -60, 60)[0]
    assert w == pytest.approx(2 * np.pi, rel=1e-9)


@pytest.mark.parametrize("builder", ["kms", "protocol"])
def test_generators_are_trace_preserving(builder):
    H, ops = models.mixed_field_ising(2), models.local_paulis(2)
    L = (lindblad.kms_generator(H, ops, 1.5, 1.0) if builder == "kms"
         else lindblad.generator(H, ops, Params(alpha=0.1, sigma=1.5, beta=1.0, omega_max=4.0)))
    assert np.allclose(np.eye(4).reshape(-1) @ L, 0, atol=1e-12)


def test_generator_gap_and_fixed_point_match_exponential():
    # gap(L) is the decay rate of exp(t L); the physical channel adds free evolution U_S(T) around
    # exp(alpha^2 L), which shifts the gap by a few percent at small N (checked separately in Step 6 notes)
    from scipy.linalg import expm
    H, ops = models.mixed_field_ising(2), models.local_paulis(2)
    p = Params(alpha=0.05, sigma=3.0, beta=1.0, omega_max=4.0)
    L = lindblad.generator(H, ops, p)
    S = expm(p.alpha**2 * L)
    assert 1 / analysis.generator_gap(L) == pytest.approx(p.alpha**2 / analysis.spectral_gap(S), rel=1e-3)
    assert trace_distance(analysis.generator_fixed_point(L), analysis.fixed_point(S)) < 1e-8


def test_kms_filter_fixed_point_near_gibbs_at_moderate_sigma():
    H, ops = models.mixed_field_ising(3), models.local_paulis(3)
    L = lindblad.kms_generator(H, ops, 1.0, 1.0)
    assert trace_distance(analysis.generator_fixed_point(L), gibbs(H, 1.0)) < 0.05


def test_mixing_rounds_many_matches_single():
    H, ops = models.mixed_field_ising(2), models.local_paulis(2)
    S = lindblad.channel(H, ops, Params(alpha=0.1, sigma=2.0, beta=1.0, omega_max=4.0))
    rho, starts = analysis.fixed_point(S), analysis.starting_states(H)
    many = analysis.mixing_rounds_many(S, rho, starts, [1e-2, 1e-3])
    for eps in (1e-2, 1e-3):
        assert many[eps] == analysis.mixing_rounds(S, rho, starts, eps)
