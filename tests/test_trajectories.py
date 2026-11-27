"""Step 4: trajectory engine."""

import numpy as np
import pytest

from sysbath import models, protocol, trajectories
from sysbath.protocol import Params

X_E = np.array([[0, 1], [1, 0]], dtype=complex)


def test_diagonal_and_hamiltonian_match_dense():
    chain = trajectories.IsingChain(3)
    H = models.mixed_field_ising(3)
    v = np.random.default_rng(0).normal(size=8) + 1j * np.random.default_rng(1).normal(size=8)
    Hv = chain.apply(v.reshape(2, 2, 2), range(0, 3)).reshape(-1)
    assert np.allclose(Hv, H @ v)


@pytest.mark.parametrize("k", range(9))
def test_coupling_tables_match_dense(k):
    n = 3
    labels = trajectories.IsingChain(n).pauli_labels()
    perm, phase = trajectories._coupling_tables(n, labels)
    label, site = labels[k]
    dense = np.kron(models.pauli(label, site, n), X_E)
    v = np.random.default_rng(k).normal(size=16) + 1j * np.random.default_rng(k + 50).normal(size=16)
    assert np.allclose(phase[k] * v[perm[k]], dense @ v)


def test_ground_state_matches_dense():
    E0, gs = trajectories.IsingChain(4).ground_state()
    assert E0 == pytest.approx(np.linalg.eigvalsh(models.mixed_field_ising(4))[0], abs=1e-9)


def test_ensemble_reproduces_exact_channel():
    n, K, R = 2, 600, 40
    p = Params(alpha=0.3, sigma=1.0, beta=np.inf, omega_max=4.0, tau=0.05)
    chain = trajectories.IsingChain(n)
    res = trajectories.run(chain, p, K, R, every=R, seed=3)
    S = protocol.channel(models.mixed_field_ising(n), models.local_paulis(n), p)
    rho = np.zeros((4, 4), complex)
    rho[0, 0] = 1
    for _ in range(R):
        rho = (S @ rho.reshape(-1)).reshape(4, 4)
    _, gs = chain.ground_state()
    F_exact = np.real(gs.conj() @ rho @ gs)
    assert abs(res["fidelity"][-1] - F_exact) < 4 * res["fidelity_se"][-1] + 0.01
