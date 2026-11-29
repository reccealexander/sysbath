"""Circuit-level Hahn et al. scheme, further models, trap analysis."""

import numpy as np
import pytest

from scripts.trap_analysis import connected_undirected, trapped
from sysbath import analysis, hahn_circuit, lindblad, models
from sysbath.protocol import gibbs, trace_distance


def test_hahn_circuit_is_trace_preserving():
    H = models.mixed_field_ising(2)
    S = hahn_circuit.channel(H, 2, 1.0, 1.0, 0.2)
    assert np.allclose(np.eye(4).reshape(-1) @ S, np.eye(4).reshape(-1), atol=1e-12)


def test_hahn_circuit_matches_its_lindbladian_at_weak_coupling():
    # sigma = 1.5: relaxation within ~15% of the second-order prediction (free evolution and Lamb shift differ)
    n, s, J = 2, 1.5, 0.05
    H, ops = models.mixed_field_ising(n), models.local_paulis(n)
    S = hahn_circuit.channel(H, n, s, 1.0, J)
    t_circuit = J**2 * 3 * n / analysis.spectral_gap(S)
    t_lindblad = 1 / analysis.generator_gap(lindblad.kms_generator(H, ops, s, 1.0))
    assert t_circuit == pytest.approx(t_lindblad, rel=0.15)
    assert trace_distance(analysis.fixed_point(S), gibbs(H, 1.0)) < 1e-3


def test_fermion_anticommutation():
    c = models.fermion_annihilators(4)
    I = np.eye(16)
    for i in range(4):
        for j in range(4):
            assert np.allclose(c[i] @ c[j].conj().T + c[j].conj().T @ c[i], I if i == j else 0)
            assert np.allclose(c[i] @ c[j] + c[j] @ c[i], 0)


@pytest.mark.parametrize("H", [models.xxz(4, 1, 0.5, 0.3), models.j1j2_square(2, 2, 1, 0.5, 0.1), models.hubbard_1d(2)])
def test_new_models_hermitian_with_unique_ground_state(H):
    assert np.allclose(H, H.conj().T)
    E = np.linalg.eigvalsh(H)
    assert E[1] - E[0] > 0.1


def test_hubbard_triplets_trapped_without_hopping():
    H = models.hubbard_1d(2)
    stuck, _, _ = trapped(H, models.fermion_couplings(2))
    assert len(stuck) == 3
    c = models.fermion_annihilators(4)
    hop = [c[i].conj().T @ c[j] for i in range(4) for j in range(4) if i != j]
    assert trapped(H, models.fermion_couplings(2) + hop)[0] == []


def test_mixed_field_ising_needs_omega_range_above_two():
    H, ops = models.mixed_field_ising(4), models.local_paulis(4)
    assert len(trapped(H, ops, 2.0)[0]) > 0 and trapped(H, ops, 4.0)[0] == []
    assert not connected_undirected(H, ops, 2.0) and connected_undirected(H, ops, 4.0)
