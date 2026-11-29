"""Trap analysis: at beta = inf with a sharp filter, only energy-lowering jumps survive. An eigenstate is
trapped if no chain of allowed jumps (nonzero coupling matrix element, E_final <= E_initial, energy change
within the omega range) leads to the ground state. Trapped states mean several fixed points.

Run from the repo root:  python3 -m scripts.trap_analysis
"""
import numpy as np

from sysbath import models


def trapped(H, ops, wmax=None, tol=1e-10, degtol=1e-9):
    E, V = np.linalg.eigh(H)
    d = len(E)
    W = sum(np.abs(V.conj().T @ A @ V) ** 2 for A in ops)  # W[j, i] = Σ_A |<j|A|i>|^2
    dE = E[:, None] - E[None, :]  # dE[j, i] = E_j - E_i
    ok = (W > tol) & (dE <= degtol)
    if wmax is not None:
        ok &= -dE <= wmax + degtol
    np.fill_diagonal(ok, False)
    reach, frontier = {0}, [0]
    while frontier:  # reverse search from the ground state
        j = frontier.pop()
        for i in np.nonzero(ok[j, :])[0]:
            if i not in reach:
                reach.add(i)
                frontier.append(i)
    stuck = [i for i in range(d) if i not in reach]
    minima = [i for i in stuck if not ok[:, i].any()]
    return stuck, minima, E


def main():
    c4 = models.fermion_annihilators(4)
    cases = {
        "mixed-field Ising N=4": (models.mixed_field_ising(4), models.local_paulis(4)),
        "XXZ N=5": (models.xxz(5, 1, 0.5, 0.3), models.local_paulis(5)),
        "J1-J2 2x2, single-site Paulis": (models.j1j2_square(2, 2, 1, 0.5, 0.1), models.local_paulis(4)),
        "Hubbard L=2, c and c^dagger": (models.hubbard_1d(2), models.fermion_couplings(2)),
        "Hubbard L=2, + c_i^dagger c_j": (models.hubbard_1d(2), models.fermion_couplings(2) +
                                          [c4[i].conj().T @ c4[j] for i in range(4) for j in range(4) if i != j]),
    }
    for name, (H, ops) in cases.items():
        for wmax in (None, 4.0, 2.0):
            stuck, minima, E = trapped(H, ops, wmax)
            print(f"{name:32s} omega <= {str(wmax):4s}: {len(stuck):2d}/{len(E)} trapped; "
                  f"local minima at E - E0 = {[round(E[i] - E[0], 3) for i in minima[:6]]}")


if __name__ == "__main__":
    main()


def remedy():
    """Does enlarging the coupling set restore sigma-independent mixing at beta = inf?"""
    from scripts.step3_scan import measure
    from sysbath import lindblad
    from sysbath.protocol import Params
    c4 = models.fermion_annihilators(4)
    pair = lambda i, j, n: [models.pauli(a, i, n) @ models.pauli(b, j, n) for a in "XYZ" for b in "XYZ"]  # noqa: E731
    H_h, H_j = models.hubbard_1d(2), models.j1j2_square(2, 2, 1, 0.5, 0.1)
    sets = {
        "Hubbard L=2, c and c^dagger": (H_h, models.fermion_couplings(2)),
        "Hubbard L=2, + hopping c_i^dagger c_j": (H_h, models.fermion_couplings(2) +
                                                  [c4[i].conj().T @ c4[j] for i in range(4) for j in range(4) if i != j]),
        "J1-J2 2x2, single-site Paulis": (H_j, models.local_paulis(4)),
        "J1-J2 2x2, + nearest-neighbour Pauli pairs": (H_j, models.local_paulis(4) + pair(0, 1, 4) + pair(2, 3, 4) +
                                                       pair(0, 2, 4) + pair(1, 3, 4)),
    }
    print("\nbeta = inf, omega uniform on [0, W]: relaxation time (fixed-point error) vs sigma")
    for name, (H, ops) in sets.items():
        row = []
        for s in (0.5, 1, 2, 4, 8):
            p = Params(alpha=0.05, sigma=s, beta=np.inf, T_over_sigma=7.0, omega_max=models.spectral_width(H))
            r = measure(lindblad.channel(H, ops, p), H, np.inf, with_mixing=False)
            row.append(f"{r['t_rel']:9.3g} ({r['fixed_point_error']:.0e})")
        print(f"  {name:44s} " + " ".join(row))


if __name__ == "__main__":
    remedy()


def connected_undirected(H, ops, wmax, tol=1e-10):
    """beta = 1 analogue: jumps in both directions with |dE| <= wmax; is every eigenstate connected?"""
    E, V = np.linalg.eigh(H)
    W = sum(np.abs(V.conj().T @ A @ V) ** 2 for A in ops)
    ok = (W > tol) & (np.abs(E[:, None] - E[None, :]) <= wmax + 1e-9)
    seen, frontier = {0}, [0]
    while frontier:
        j = frontier.pop()
        for i in np.nonzero(ok[j, :] | ok[:, j])[0]:
            if i not in seen:
                seen.add(i)
                frontier.append(i)
    return len(seen) == len(E)


def predicted_ranges():
    """Smallest omega_max with no trapped states (beta = inf) / a connected graph (beta = 1)."""
    cases = {
        "XXZ chain, N=4": (models.xxz(4, 1, 0.5, 0.3), models.local_paulis(4)),
        "XXZ chain, N=5": (models.xxz(5, 1, 0.5, 0.3), models.local_paulis(5)),
        "Hubbard L=2": (models.hubbard_1d(2), models.fermion_couplings(2)),
        "mixed-field Ising, N=4": (models.mixed_field_ising(4), models.local_paulis(4)),
        "J1-J2 2x2": (models.j1j2_square(2, 2, 1, 0.5, 0.1), models.local_paulis(4)),
    }
    grid = np.arange(0.05, 13, 0.05)
    print("\npredicted minimum omega range from the jump graph")
    for name, (H, ops) in cases.items():
        w_inf = next((w for w in grid if not trapped(H, ops, w)[0]), float("inf"))
        w_one = next((w for w in grid if connected_undirected(H, ops, w)), float("inf"))
        print(f"  {name:24s} beta = inf: {w_inf:.2f}   beta = 1: {w_one:.2f}")


if __name__ == "__main__":
    predicted_ranges()
