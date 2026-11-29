"""Do the Step 3 conclusions hold for other models?

Models: XXZ chain (Jxy = 1, Jz = 0.5, field 0.3), frustrated J1-J2 Heisenberg cluster (J2/J1 = 0.5, field 0.1),
1D Hubbard (U = 4, half filling, Zeeman 0.1; couplings c, c^dagger), plus the mixed-field Ising chain for reference.
Fast (second-order) engine, alpha = 0.05, as in Step 3.

Run from the repo root:
    python3 -m scripts.models_scan main    # 4-5 qubit systems, full grid
    python3 -m scripts.models_scan big     # 6-qubit systems, subset, beta = 1
    python3 -m scripts.models_scan range   # minimum omega range at sigma = 4
Writes data/models_<part>.jsonl.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.step3_scan import measure
from sysbath import lindblad, models
from sysbath.protocol import Params

ALPHA = 0.05


def systems(part):
    if part in ("main", "range"):
        return {
            "XXZ chain, N=4": (models.xxz(4, 1.0, 0.5, 0.3), models.local_paulis(4)),
            "XXZ chain, N=5": (models.xxz(5, 1.0, 0.5, 0.3), models.local_paulis(5)),
            "J1-J2 2x2": (models.j1j2_square(2, 2, 1.0, 0.5, 0.1), models.local_paulis(4)),
            "Hubbard L=2": (models.hubbard_1d(2), models.fermion_couplings(2)),
            "mixed-field Ising, N=4": (models.mixed_field_ising(4), models.local_paulis(4)),
        }
    return {
        "XXZ chain, N=6": (models.xxz(6, 1.0, 0.5, 0.3), models.local_paulis(6)),
        "J1-J2 2x3": (models.j1j2_square(2, 3, 1.0, 0.5, 0.1), models.local_paulis(6)),
        "Hubbard L=3": (models.hubbard_1d(3), models.fermion_couplings(3)),
    }


def jobs(part, H):
    W = models.spectral_width(H)
    if part == "main":
        modes = {"uniform [0, W]": dict(omega_max=W), "uniform [0, 4]": dict(omega_max=4.0),
                 "uniform [0, 2]": dict(omega_max=2.0), "fixed 1.0": dict(omega_max=W, omega_fixed=1.0)}
        return [(b, m, kw, s) for b in (1.0, np.inf) for m, kw in modes.items() for s in (0.5, 1, 2, 4, 8)]
    if part == "big":
        modes = {"uniform [0, W]": dict(omega_max=W), "uniform [0, 4]": dict(omega_max=4.0),
                 "fixed 1.0": dict(omega_max=W, omega_fixed=1.0)}
        return [(1.0, m, kw, s) for m, kw in modes.items() for s in (1, 4, 8)]
    if part == "range":
        return [(b, f"uniform [0, {w:g}]", dict(omega_max=w), 4.0)
                for b in (1.0, np.inf) for w in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)]
    raise SystemExit(f"unknown part {part!r}")


def main(part):
    path = Path("data") / f"models_{part}.jsonl"
    path.write_text("")
    t0 = time.time()
    for name, (H, ops) in systems(part).items():
        n = int(round(np.log2(H.shape[0])))
        for beta, mode, kw, s in jobs(part, H):
            p = Params(alpha=ALPHA, sigma=s, beta=beta, T_over_sigma=5.0 if np.isfinite(beta) else 7.0, **kw)
            S = lindblad.channel(H, ops, p, exponentiate=n < 6)
            rec = {"model": name, "qubits": n, "beta": "inf" if np.isinf(beta) else beta, "omega": mode,
                   "sigma": s, "alpha": ALPHA, "omega_max": p.omega_max, "spectral_width": models.spectral_width(H)}
            rec.update(measure(S, H, beta, with_mixing=n <= 5))
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{time.time() - t0:5.0f}s] {name} beta={rec['beta']} {mode} sigma={s}: "
                  f"t_rel={rec['t_rel']:.3g} err={rec['fixed_point_error']:.2e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
