"""Step 5: accuracy versus cost, with the exact engine (so that alpha-dependent errors are included).

For each (N, beta, sigma, alpha) on a grid, records the fixed-point error and the rounds needed to come
within eps of the fixed point (worst of five starting states) for several eps.

Run from the repo root:
    python3 -m scripts.step5_scan n3     # N = 3, beta = 1 and inf, full grid
    python3 -m scripts.step5_scan n4     # N = 4, beta = 1 and inf, reduced grid
    python3 -m scripts.step5_scan n3ext_alpha | n3ext_sigma | n4ext_alpha   # grid extensions
Writes data/step5_<part>.jsonl.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from sysbath import analysis, models, protocol
from sysbath.protocol import Params, gibbs, trace_distance

EPS_CONV = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
OMEGA_MAX = 4.0  # the range that worked best in Steps 3-4
T_OVER_SIGMA = 5.0

GRIDS = {
    "n3": dict(n=3, sigmas=[0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8], alphas=[0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]),
    "n4": dict(n=4, sigmas=[0.75, 1, 1.5, 2, 3, 4], alphas=[0.05, 0.1, 0.2, 0.3]),
    # extensions after the first pass found the optimum at the largest alpha / sigma on the grid
    "n3ext_alpha": dict(n=3, sigmas=[1, 1.5, 2, 3, 4, 6, 8], alphas=[0.5, 0.6, 0.8]),
    "n3ext_sigma": dict(n=3, sigmas=[10, 12], alphas=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8], betas=[1.0]),
    "n4ext_alpha": dict(n=4, sigmas=[1, 1.5, 2, 3, 4], alphas=[0.4, 0.5, 0.6]),
    # the protocol at N = 2, for the comparison with the Hahn et al. circuit
    "n2": dict(n=2, sigmas=[0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12], alphas=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
               betas=[1.0]),
}


def main(part):
    g = GRIDS[part]
    n = g["n"]
    H, ops = models.mixed_field_ising(n), models.local_paulis(n)
    starts = analysis.starting_states(H)
    path = Path("data") / f"step5_{part}.jsonl"
    path.write_text("")
    t0 = time.time()
    for beta in g.get("betas", [1.0, np.inf]):
        target = gibbs(H, beta)
        for s in g["sigmas"]:
            for a in g["alphas"]:
                p = Params(alpha=a, sigma=s, beta=beta, omega_max=OMEGA_MAX, T_over_sigma=T_OVER_SIGMA)
                S = protocol.channel(H, ops, p)
                rho = analysis.fixed_point(S)
                rec = dict(N=n, beta="inf" if np.isinf(beta) else beta, sigma=s, alpha=a, T=p.T,
                           omega_max=OMEGA_MAX, gap=analysis.spectral_gap(S),
                           fixed_point_error=trace_distance(rho, target),
                           rounds={str(e): r for e, r in analysis.mixing_rounds_many(S, rho, starts, EPS_CONV).items()})
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{time.time() - t0:6.0f}s] N={n} beta={rec['beta']} sigma={s} alpha={a}: "
                      f"err={rec['fixed_point_error']:.2e} rounds(1e-3)={rec['rounds']['0.001']:.0f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
