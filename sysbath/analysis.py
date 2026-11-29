"""Convergence diagnostics for a one-round superoperator S (row-major vec, d^2 x d^2)."""

from __future__ import annotations

import numpy as np

from .protocol import trace_distance


def fixed_point(S: np.ndarray) -> np.ndarray:
    """Solve (S - I) v = 0 with Tr = 1 (least squares if the fixed point is not unique)."""
    D = S.shape[0]
    d = int(round(np.sqrt(D)))
    M = S - np.eye(D)
    M[0, :] = np.eye(d).reshape(-1)  # replace one equation by the trace condition
    b = np.zeros(D, dtype=complex)
    b[0] = 1.0
    try:
        v = np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        v = np.linalg.lstsq(M, b, rcond=None)[0]
    rho = v.reshape(d, d)
    return 0.5 * (rho + rho.conj().T)


def spectral_gap(S: np.ndarray) -> float:
    """1 - |lambda_2|: per-round relaxation rate of the slowest mode."""
    mags = np.sort(np.abs(np.linalg.eigvals(S)))[::-1]
    return float(1.0 - mags[1])


def product_state(bits: str) -> np.ndarray:
    v = np.zeros(2 ** len(bits), dtype=complex)
    v[int(bits, 2)] = 1.0
    return np.outer(v, v.conj())


def starting_states(H: np.ndarray) -> dict[str, np.ndarray]:
    """A spread of initial states; the mixing time is taken as the worst of them."""
    d = H.shape[0]
    n = int(round(np.log2(d)))
    E, V = np.linalg.eigh(H)
    top = np.outer(V[:, -1], V[:, -1].conj())
    neel = "".join("01"[k % 2] for k in range(n))
    return {
        "maximally mixed": np.eye(d) / d,
        "highest-energy eigenstate": top,
        "all 0": product_state("0" * n),
        "all 1": product_state("1" * n),
        "neel": product_state(neel),
    }


def mixing_rounds(S: np.ndarray, rho_fix: np.ndarray, starts: dict[str, np.ndarray],
                  eps: float = 0.01, max_doublings: int = 24) -> float:
    """Smallest m with max_start D(S^m rho0, rho_fix) <= eps (inf if > 2^max_doublings).

    Uses binary lifting on S^(2^k): trace distance to a fixed point never increases under a
    channel, so the greedy high-bit-first search finds the exact threshold.
    """
    d = rho_fix.shape[0]
    vecs = np.stack([r.reshape(-1) for r in starts.values()], axis=1)  # (d^2, n_starts)

    def worst(v):
        return max(trace_distance(v[:, k].reshape(d, d), rho_fix) for k in range(v.shape[1]))

    if worst(vecs) <= eps:
        return 0.0
    powers = [S]
    for _ in range(max_doublings):
        powers.append(powers[-1] @ powers[-1])
    if worst(powers[-1] @ vecs) > eps:
        return float("inf")
    m, cur = 0, vecs
    for k in range(max_doublings, -1, -1):
        trial = powers[k] @ cur
        if worst(trial) > eps:
            m += 2**k
            cur = trial
    return float(m + 1)


def mixing_rounds_many(S: np.ndarray, rho_fix: np.ndarray, starts: dict[str, np.ndarray],
                       eps_list: list[float], max_doublings: int = 26) -> dict[float, float]:
    """mixing_rounds for several tolerances, sharing the powers S^(2^k)."""
    d = rho_fix.shape[0]
    vecs = np.stack([r.reshape(-1) for r in starts.values()], axis=1)

    def worst(v):
        return max(trace_distance(v[:, k].reshape(d, d), rho_fix) for k in range(v.shape[1]))

    powers = [S]
    for _ in range(max_doublings):
        powers.append(powers[-1] @ powers[-1])
    out = {}
    for eps in eps_list:
        if worst(vecs) <= eps:
            out[eps] = 0.0
            continue
        if worst(powers[-1] @ vecs) > eps:
            out[eps] = float("inf")
            continue
        m, cur = 0, vecs
        for k in range(max_doublings, -1, -1):
            trial = powers[k] @ cur
            if worst(trial) > eps:
                m += 2**k
                cur = trial
        out[eps] = float(m + 1)
    return out


def generator_gap(L: np.ndarray) -> float:
    """Smallest nonzero decay rate -Re(lambda) of a Lindbladian (relaxation rate of the slowest mode)."""
    re = np.sort(-np.real(np.linalg.eigvals(L)))
    return float(re[1])


def generator_fixed_point(L: np.ndarray) -> np.ndarray:
    """Null vector of L with unit trace."""
    D = L.shape[0]
    d = int(round(np.sqrt(D)))
    M = L.copy()
    M[0, :] = np.eye(d).reshape(-1)
    b = np.zeros(D, dtype=complex)
    b[0] = 1.0
    rho = np.linalg.lstsq(M, b, rcond=None)[0].reshape(d, d)
    return 0.5 * (rho + rho.conj().T)
