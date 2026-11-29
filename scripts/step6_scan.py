"""Step 6: the protocol versus the fixed-centre filter of Hahn, Parameswaran & Placke.

Both are compared through their second-order (dissipative) Lindbladians on the same model, couplings and
normalisation over couplings, at beta = 1 (their setting). Relaxation time = 1/(smallest nonzero decay
rate of L), in units of Lindblad time.

Run from the repo root:  python3 -m scripts.step6_scan
Writes data/step6.jsonl.
"""

import json
import time
from pathlib import Path

import numpy as np

from sysbath import analysis, lindblad, models
from sysbath.protocol import Params, gibbs, trace_distance

BETA = 1.0
SIGMAS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10]
SIGMAS_N6 = [0.5, 1, 1.5, 2, 4]


def schemes(H, ops, sigma):
    W = models.spectral_width(H)
    yield "Hahn et al. filter", lambda: lindblad.kms_generator(H, ops, sigma, BETA, "hahn")
    yield "Hahn et al. filter, matched norm", lambda: lindblad.kms_generator(H, ops, sigma, BETA, "matched")
    for label, kw in (("protocol, ω on [0, 4]", dict(omega_max=4.0)),
                      ("protocol, ω on [0, W]", dict(omega_max=W)),
                      ("protocol, ω fixed at 1.0", dict(omega_max=W, omega_fixed=1.0))):
        p = Params(alpha=0.05, sigma=sigma, beta=BETA, **kw)  # alpha only rescales time; L is alpha-free
        yield label, (lambda p=p: lindblad.generator(H, ops, p))


def main():
    path = Path("data/step6.jsonl")
    path.write_text("")
    t0 = time.time()
    for n in (2, 3, 4, 5, 6):
        H, ops = models.mixed_field_ising(n), models.local_paulis(n)
        target = gibbs(H, BETA)
        for s in (SIGMAS if n < 6 else SIGMAS_N6):
            for label, build in schemes(H, ops, s):
                if n == 6 and "[0, W]" in label:
                    continue
                L = build()
                gap = analysis.generator_gap(L)
                connected = gap > 1e-10
                rec = dict(N=n, beta=BETA, sigma=s, scheme=label,
                           t_rel=1 / gap if connected else float("inf"), unique_fixed_point=connected,
                           fixed_point_error=trace_distance(analysis.generator_fixed_point(L), target)
                           if connected else float("nan"))
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{time.time() - t0:5.0f}s] N={n} sigma={s} {label}: t_rel={rec['t_rel']:.3g} "
                      f"err={rec['fixed_point_error']:.2e}", flush=True)


if __name__ == "__main__":
    main()
