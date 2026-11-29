"""Step 4: how ground-state preparation time scales with system size N (trajectory engine).

Run from the repo root:
    python3 -m scripts.step4_scan uniform4     # omega uniform on [0, 4]
    python3 -m scripts.step4_scan uniformW     # omega uniform on [0, W], W = spectral width
    python3 -m scripts.step4_scan sigma        # N = 8, [0, 4], sigma = 1, 2, 4
    python3 -m scripts.step4_scan n12          # N = 12, [0, 4], 32 trajectories
    python3 -m scripts.step4_scan n10long      # N = 10, [0, 4], 3500 rounds (to the plateau)

Each run appends one JSON record per (N, setting) to data/step4_<part>.jsonl.
Setting: mixed-field Ising, beta = inf (ground state), alpha = 0.2, start |0...0>.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from sysbath import trajectories
from sysbath.protocol import Params

ALPHA, TAU, K = 0.2, 0.1, 48


def one(n, sigma, wmax_mode, rounds, seed=0, k=K):
    chain = trajectories.IsingChain(n)
    W = chain.spectral_width()
    wmax = W if wmax_mode == "W" else float(wmax_mode)
    p = Params(alpha=ALPHA, sigma=sigma, beta=np.inf, omega_max=wmax, T_over_sigma=5.0, tau=TAU)
    t = time.time()
    res = trajectories.run(chain, p, k, rounds, every=5, seed=seed)
    res.update(N=n, sigma=sigma, omega_max=wmax, omega_mode=f"[0, {wmax_mode}]", alpha=ALPHA, tau=TAU,
               K=k, spectral_width=W, seconds=time.time() - t)
    return res


def main(part):
    path = Path("data") / f"step4_{part}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("")
    if part == "uniform4":
        jobs = [(n, 2.0, "4", 1500) for n in (4, 6, 8, 10)]
    elif part == "uniformW":
        jobs = [(n, 2.0, "W", 400 * n) for n in (4, 6, 8, 10)]
    elif part == "sigma":
        jobs = [(8, s, "4", 1500) for s in (1.0, 2.0, 4.0)]
    elif part == "n12":  # larger system
        jobs = [(12, 2.0, "4", 1800, 32)]
    elif part == "n10long":  # run N = 10 to its plateau
        jobs = [(10, 2.0, "4", 3500)]
    else:
        raise SystemExit(f"unknown part {part!r}")
    for job in jobs:
        n, s, mode, rounds = job[:4]
        res = one(n, s, mode, rounds, k=job[4] if len(job) > 4 else K)
        with path.open("a") as f:
            f.write(json.dumps(res) + "\n")
        F = np.array(res["fidelity"])
        hit = np.nonzero(F >= 0.5)[0]
        r_half = res["rounds"][hit[0]] if hit.size else None
        print(f"N={n} sigma={s} omega=[0,{mode}] W={res['spectral_width']:.2f}: final F={F[-1]:.3f}, "
              f"rounds to F>=0.5: {r_half}, {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
