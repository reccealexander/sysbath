"""Step 3: mixing and fixed-point accuracy versus filter width sigma.

Run from the repo root:
    python3 -m scripts.step3_scan main        # N = 2..5, both models, all omega modes  (~minutes)
    python3 -m scripts.step3_scan n6          # N = 6 subset (slower: dense eigenvalues)
    python3 -m scripts.step3_scan safeguard   # exact engine at N = 3 vs fast engine

Each part appends one JSON record per data point to data/step3_<part>.jsonl.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from sysbath import analysis, lindblad, models, protocol
from sysbath.protocol import Params, gibbs, trace_distance

ALPHA = 0.05
SIGMAS = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 10]
MODELS = {"mixed-field Ising": models.mixed_field_ising, "TFIM (control)": models.tfim}


def omega_modes(H):
    W = models.spectral_width(H)
    return {
        "uniform [0, W]": {"omega_max": W},
        "uniform [0, 2]": {"omega_max": 2.0},
        "uniform [0, 4]": {"omega_max": 4.0},
        "fixed 1.0": {"omega_max": W, "omega_fixed": 1.0},
        "fixed 2.0": {"omega_max": W, "omega_fixed": 2.0},
    }


def params(beta, sigma, mode):
    return Params(alpha=ALPHA, sigma=sigma, beta=beta, T_over_sigma=5.0 if np.isfinite(beta) else 7.0, **mode)


def measure(S, H, beta, with_mixing):
    gap = analysis.spectral_gap(S)
    rec = {"gap": gap, "t_rel": ALPHA**2 / gap if gap > 1e-12 else float("inf")}
    if gap <= 1e-12:
        # several fixed points: the channel splits the state space (e.g. fixed omega misses gaps)
        rec.update(unique_fixed_point=False, fixed_point_error=float("nan"))
        if with_mixing:
            rec.update({"rounds_to_0.01": float("inf"), "t_mix": float("inf")})
        return rec
    rho = analysis.fixed_point(S)
    rec.update(unique_fixed_point=True, fixed_point_error=trace_distance(rho, gibbs(H, beta)))
    if with_mixing:
        rounds = analysis.mixing_rounds(S, rho, analysis.starting_states(H), eps=0.01)
        rec["rounds_to_0.01"] = rounds
        rec["t_mix"] = ALPHA**2 * rounds
    return rec


def run(part):
    out = Path("data")
    out.mkdir(exist_ok=True)
    path = out / f"step3_{part}.jsonl"
    path.write_text("")
    jobs = []
    if part == "main":
        for mname in MODELS:
            for n in (2, 3, 4, 5):
                for beta in (1.0, np.inf):
                    for mode in omega_modes(MODELS[mname](n)):
                        for s in SIGMAS:
                            jobs.append((mname, n, beta, mode, s))
    elif part == "n6":
        for mode in ("uniform [0, W]", "fixed 1.0"):
            for s in (1, 2, 4, 8):
                jobs.append(("mixed-field Ising", 6, 1.0, mode, s))
    elif part == "safeguard":
        for mode in ("uniform [0, W]", "fixed 1.0"):
            for s in SIGMAS:
                jobs.append(("mixed-field Ising", 3, 1.0, mode, s))
    else:
        raise SystemExit(f"unknown part {part!r}")

    t0 = time.time()
    for k, (mname, n, beta, mode, s) in enumerate(jobs):
        H = MODELS[mname](n)
        ops = models.local_paulis(n)
        p = params(beta, s, omega_modes(H)[mode])
        rec = {"model": mname, "N": n, "beta": "inf" if np.isinf(beta) else beta, "omega": mode,
               "sigma": s, "alpha": ALPHA, "omega_max": p.omega_max}
        Sf = lindblad.channel(H, ops, p, exponentiate=n < 6)
        rec.update(measure(Sf, H, beta, with_mixing=n <= 5))
        if part == "safeguard":
            Se = protocol.channel(H, ops, p)
            ex = measure(Se, H, beta, with_mixing=False)
            rec["exact_gap"] = ex["gap"]
            rec["exact_fixed_point_error"] = ex["fixed_point_error"]
            rec["engines_fixed_point_distance"] = trace_distance(analysis.fixed_point(Se), analysis.fixed_point(Sf))
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{k + 1}/{len(jobs)} {time.time() - t0:6.0f}s] {mname} N={n} beta={rec['beta']} "
              f"{mode} sigma={s}: t_rel={rec['t_rel']:.3g} err={rec['fixed_point_error']:.2e}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "main")
