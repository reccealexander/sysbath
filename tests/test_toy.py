"""Step-1 validation: one system qubit + one ancilla vs golden-rule predictions."""

import numpy as np
import pytest

from sysbath import toy
from sysbath.protocol import Params, channel, fixed_point, gibbs, spectral_gap, trace_distance

NU = 1.0
H = toy.hamiltonian(NU)


def run(**kw):
    p = Params(**{"alpha": 0.05, "sigma": 4.0, "beta": 1.0, "omega_max": 2.0, **kw})
    S = channel(H, [toy.X], p)
    return p, S


def test_channel_is_trace_preserving():
    _, S = run()
    # row-major vec: trace functional is vec(I)
    assert np.allclose(np.eye(2).reshape(-1) @ S, np.eye(2).reshape(-1), atol=1e-10)


@pytest.mark.parametrize("sigma", [1.0, 2.0, 4.0, 8.0])
def test_fixed_point_matches_golden_rule(sigma):
    p, S = run(sigma=sigma)
    rho = fixed_point(S)
    assert rho[1, 1].real / rho[0, 0].real == pytest.approx(toy.predicted_ratio(NU, p), rel=1e-3)


def test_fixed_point_approaches_gibbs_as_sigma_grows():
    errs = [trace_distance(fixed_point(run(sigma=s)[1]), gibbs(H, 1.0)) for s in (2.0, 4.0, 8.0)]
    assert errs[0] > errs[1] > errs[2]
    # observed ~1/sigma^2 for this symmetric toy (the paper's beta/sigma bound is worst case)
    assert errs[0] / errs[2] > 8


@pytest.mark.parametrize("sigma", [2.0, 4.0, 8.0])
def test_gap_is_sigma_independent_for_uniform_omega(sigma):
    p, S = run(sigma=sigma)
    assert spectral_gap(S) == pytest.approx(toy.large_sigma_gap(p), rel=5e-3)


def test_gap_scales_as_alpha_squared():
    g1 = spectral_gap(run(alpha=0.025)[1])
    g2 = spectral_gap(run(alpha=0.05)[1])
    assert g2 / g1 == pytest.approx(4.0, rel=1e-2)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_zero_temperature_heating_tail(sigma):
    p, S = run(sigma=sigma, beta=np.inf)
    rho = fixed_point(S)
    assert rho[1, 1].real / rho[0, 0].real == pytest.approx(toy.predicted_ratio(NU, p), rel=0.1)


def test_zero_temperature_floor_set_by_pulse_truncation():
    # residual p_e falls ~ exp(-(T/sigma)^2 / 2): the cutoff at ±T acts like an abrupt edge
    pe = [fixed_point(run(sigma=4.0, beta=np.inf, T_over_sigma=r)[1])[1, 1].real for r in (4.0, 5.0, 6.0)]
    slopes = -np.diff(np.log(pe))
    assert slopes == pytest.approx([(25 - 16) / 2, (36 - 25) / 2], rel=0.1)


def test_negative_control_fixed_omega_gap_collapses():
    # fixed detuned w: gap ~ sigma exp(-2 sigma^2 delta^2) -> exponentially slow mixing
    gaps = {}
    for s in (1.0, 2.0, 4.0, 8.0):
        p, S = run(sigma=s, omega_fixed=1.2)
        gaps[s] = spectral_gap(S)
        assert gaps[s] == pytest.approx(toy.predicted_gap(NU, p), rel=0.07)
    assert gaps[8.0] < 0.05 * gaps[2.0]
