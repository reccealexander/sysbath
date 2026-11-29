"""Circuit-level Hahn et al. scheme -- accuracy, mixing and cost, for comparison with the protocol (Step 5).

Run from the repo root:  python3 -m scripts.hahn_circuit_scan
Writes data/hahn_circuit.jsonl. Same error budget as Step 5: fixed-point error <= eps/2 and convergence to within
eps/2 of the fixed point (worst of five starts). Cost = cycles x T, with T = 6 sigma (their window).
"""

import json
import time
from pathlib import Path

import numpy as np

from scripts.step5_scan import EPS_CONV
from sysbath import analysis, hahn_circuit, models
from sysbath.protocol import gibbs, trace_distance

BETA = 1.0
SIGMAS = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5]
JS = [0.05, 0.1, 0.2, 0.3]


def main():
    path = Path("data/hahn_circuit.jsonl")
    path.write_text("")
    t0 = time.time()
    for n in (2, 3, 4):
        H = models.mixed_field_ising(n)
        target, starts = gibbs(H, BETA), analysis.starting_states(H)
        for s in SIGMAS:
            for J in JS:
                S = hahn_circuit.channel(H, n, s, BETA, J)
                gap = analysis.spectral_gap(S)
                rec = dict(N=n, beta=BETA, sigma=s, J=J, n_ancillas=3 * n, cycle_time=6 * s, gap=gap,
                           t_rel_scaled=J**2 * 3 * n / gap if gap > 1e-12 else float("inf"))
                if gap > 1e-12:
                    rho = analysis.fixed_point(S)
                    rec["fixed_point_error"] = trace_distance(rho, target)
                    rec["rounds"] = {str(e): r for e, r in analysis.mixing_rounds_many(S, rho, starts, EPS_CONV).items()}
                else:
                    rec["fixed_point_error"] = float("nan")
                    rec["rounds"] = {str(e): float("inf") for e in EPS_CONV}
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{time.time() - t0:5.0f}s] N={n} sigma={s} J={J}: t_rel={rec['t_rel_scaled']:.3g} "
                      f"err={rec['fixed_point_error']:.2e} cycles(1e-3)={rec['rounds']['0.001']:.0f}", flush=True)


if __name__ == "__main__":
    main()
