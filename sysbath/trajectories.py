"""Pure-state trajectory engine for the protocol (Step 4).

Each round maps a pure system state to a pure state (Ding, Zhan, Preskill & Lin, v3 Sec. V):
  1. draw a coupling P_j (single-site Pauli), a bath frequency w, and the ancilla's starting
     eigenstate |a> with probability p_a(w);
  2. evolve |psi>|a> over [-T, T] with the same symmetric splitting as protocol.py:
         W_m(tau/2) . exp(-i (H + H_E) tau) . W_m(tau/2),   W_m = exp(-i alpha f_m P_j⊗X_E tau/2)
     (for Hermitian A the coupling A⊗B + A^†⊗B^† is A ⊗ X_E);
  3. measure the ancilla in {|0>, |1>} and keep the normalised branch.
Averaged over trajectories this reproduces the exact one-round channel. Memory is 2^(N+1) per
trajectory (versus 4^N for a density matrix), so larger N is reachable.

The system Hamiltonian is the mixed-field Ising family H = J Σ Z Z + g Σ X + h Σ Z, applied with a
second-order Trotter step exp(-i D tau/2) exp(-i g Σ X tau) exp(-i D tau/2), D = diagonal part.
Many trajectories are propagated together as one array of shape (K, 2, ..., 2, 2):
axis 0 = trajectory, axes 1..N = system qubits (qubit 0 first), last axis = ancilla.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .protocol import Params, envelope


@dataclass(frozen=True)
class IsingChain:
    n: int
    J: float = 1.0
    g: float = 0.9045
    h: float = 0.809

    def diagonal(self) -> np.ndarray:
        """Diagonal part J Σ z_i z_{i+1} + h Σ z_i as an array of shape (2,)*n, z = +1 for |0>."""
        z = np.array([1.0, -1.0])
        D = np.zeros((2,) * self.n)
        for i in range(self.n):
            shape = [1] * self.n
            shape[i] = 2
            D = D + self.h * z.reshape(shape)
            if i < self.n - 1:
                shape2 = [1] * self.n
                shape2[i], shape2[i + 1] = 2, 2
                D = D + self.J * np.outer(z, z).reshape(shape2)
        return D

    def apply(self, psi: np.ndarray, sys_axes: range) -> np.ndarray:
        """H psi for an array whose system qubits sit on `sys_axes`."""
        D = self.diagonal().reshape([1] * sys_axes.start + [2] * self.n + [1] * (psi.ndim - sys_axes.stop))
        out = D * psi
        for ax in sys_axes:
            out = out + self.g * np.flip(psi, axis=ax)
        return out

    def ground_state(self) -> tuple[float, np.ndarray]:
        d = 2**self.n
        op = LinearOperator((d, d), matvec=lambda v: self.apply(v.reshape((2,) * self.n), range(0, self.n)).reshape(-1),
                            dtype=complex)
        E, V = eigsh(op, k=1, which="SA", tol=1e-12)
        return float(E[0]), V[:, 0] / np.linalg.norm(V[:, 0])

    def spectral_width(self) -> float:
        d = 2**self.n
        op = LinearOperator((d, d), matvec=lambda v: self.apply(v.reshape((2,) * self.n), range(0, self.n)).reshape(-1),
                            dtype=complex)
        lo = eigsh(op, k=1, which="SA", tol=1e-10, return_eigenvectors=False)[0]
        hi = eigsh(op, k=1, which="LA", tol=1e-10, return_eigenvectors=False)[0]
        return float(hi - lo)

    def pauli_labels(self) -> list[tuple[str, int]]:
        return [(a, i) for i in range(self.n) for a in "XYZ"]


def _coupling_tables(n: int, labels: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """For each coupling P_j ⊗ X_E: (P⊗X psi)[x] = phase[x] * psi[perm[x]] on the flat index
    x = s*2 + a (s = system index with qubit 0 as the most significant bit)."""
    D = 2 ** (n + 1)
    x = np.arange(D)
    s, a = x >> 1, x & 1
    perms, phases = [], []
    for label, j in labels:
        mask = 1 << (n - 1 - j)
        src_s = s ^ mask if label in "XY" else s
        src = (src_s << 1) | (a ^ 1)  # X_E flips the ancilla
        bit = (src_s >> (n - 1 - j)) & 1  # bit of the *source* basis state
        if label == "X":
            ph = np.ones(D, complex)
        elif label == "Y":  # Y|0> = i|1>, Y|1> = -i|0>
            ph = np.where(bit == 0, 1j, -1j)
        else:  # Z
            ph = np.where(bit == 0, 1.0, -1.0).astype(complex)
        perms.append(src)
        phases.append(ph)
    return np.array(perms), np.array(phases)


class TrajectoryEngine:
    def __init__(self, chain: IsingChain, p: Params, n_traj: int, seed: int = 0):
        self.chain, self.p, self.K = chain, p, n_traj
        self.n = chain.n
        self.rng = np.random.default_rng(seed)
        self.labels = chain.pauli_labels()
        self.perm_table, self.phase_table = _coupling_tables(self.n, self.labels)
        M = int(np.ceil(2 * p.T / p.tau))
        t_mid = (np.arange(M) + 0.5) * p.tau - p.T
        self.thetas = p.alpha * envelope(t_mid, p.sigma) * p.tau / 2
        shape = (1,) + (2,) * self.n + (1,)
        self.diag_half = np.exp(-0.5j * p.tau * chain.diagonal()).reshape(shape)
        self.cx, self.sx = np.cos(chain.g * p.tau), np.sin(chain.g * p.tau)

    def _free_step(self, Psi: np.ndarray, anc_phase: np.ndarray) -> np.ndarray:
        Psi = Psi * self.diag_half
        for ax in range(1, self.n + 1):  # exp(-i g tau X) on every qubit (they commute)
            Psi = self.cx * Psi - 1j * self.sx * np.flip(Psi, axis=ax)
        Psi = Psi * self.diag_half
        return Psi * anc_phase  # exp(-i H_E tau) = exp(i w tau Z / 2)

    def step(self, psi: np.ndarray) -> np.ndarray:
        """One round for every trajectory. psi: (K, 2^n) normalised system states."""
        K, n, p = self.K, self.n, self.p
        if p.omega_fixed is not None:
            w = np.full(K, p.omega_fixed)
        else:
            w = self.rng.uniform(0.0, p.omega_max, K)
        p1 = np.zeros(K) if np.isinf(p.beta) else 1.0 / (1.0 + np.exp(p.beta * w))
        a = (self.rng.random(K) < p1).astype(int)
        op = self.rng.integers(len(self.labels), size=K)
        perm, phase = self.perm_table[op], self.phase_table[op]  # (K, 2^(n+1))

        Psi = np.zeros((K, 2**n, 2), complex)
        Psi[np.arange(K), :, a] = psi
        Psi = Psi.reshape((K,) + (2,) * (n + 1))
        anc_phase = np.stack([np.exp(0.5j * w * p.tau), np.exp(-0.5j * w * p.tau)], axis=1)
        anc_phase = anc_phase.reshape((K,) + (1,) * n + (2,))

        flat_shape = (K, 2 ** (n + 1))
        for th in self.thetas:
            c, s = np.cos(th), np.sin(th)
            for half in (0, 1):
                if half:
                    Psi = self._free_step(Psi, anc_phase)
                flat = Psi.reshape(flat_shape)
                flat = c * flat - 1j * s * phase * np.take_along_axis(flat, perm, axis=1)
                Psi = flat.reshape(Psi.shape)
        # measure the ancilla
        Psi = Psi.reshape(K, 2**n, 2)
        prob1 = np.sum(np.abs(Psi[:, :, 1]) ** 2, axis=1)
        b = (self.rng.random(K) < prob1).astype(int)
        out = Psi[np.arange(K), :, b]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def energies(self, psi: np.ndarray) -> np.ndarray:
        Hpsi = self.chain.apply(psi.reshape((self.K,) + (2,) * self.n), range(1, self.n + 1)).reshape(self.K, -1)
        return np.real(np.sum(psi.conj() * Hpsi, axis=1))


def product_state(n: int, bits: str, K: int) -> np.ndarray:
    psi = np.zeros((K, 2**n), complex)
    psi[:, int(bits, 2)] = 1.0
    return psi


def run(chain: IsingChain, p: Params, n_traj: int, n_rounds: int, start: str | None = None,
        seed: int = 0, every: int = 1) -> dict:
    """Ensemble-averaged energy and ground-state fidelity versus round, from a hot product state."""
    eng = TrajectoryEngine(chain, p, n_traj, seed)
    E0, gs = chain.ground_state()
    psi = product_state(chain.n, start or "0" * chain.n, n_traj)
    rounds, E, F, Fse = [], [], [], []

    def record(r):
        e = eng.energies(psi)
        f = np.abs(psi @ gs.conj()) ** 2
        rounds.append(r)
        E.append(float(e.mean()))
        F.append(float(f.mean()))
        Fse.append(float(f.std(ddof=1) / np.sqrt(n_traj)))

    record(0)
    for r in range(1, n_rounds + 1):
        psi = eng.step(psi)
        if r % every == 0:
            record(r)
    return {"rounds": rounds, "energy": E, "fidelity": F, "fidelity_se": Fse, "E0": E0}
