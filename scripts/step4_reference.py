"""Step 4 reference curves from the superoperator engines (same settings as step4_scan).

Exact engine for N = 2-4, fast engine for N = 2-6. Writes data/step4_reference.jsonl.
Run from the repo root:  python3 -m scripts.step4_reference
"""
import json
from pathlib import Path

import numpy as np

from sysbath import lindblad, models, protocol, trajectories
from sysbath.protocol import Params

ALPHA, SIGMA, TAU = 0.2, 2.0, 0.1


def curve(S, H, gs, n, rounds, every=5):
    d = 2**n
    v = np.zeros(d * d, complex)
    v[0] = 1.0  # |0...0><0...0|
    out_r, out_F = [], []
    Hflat = H.T.reshape(-1)  # Tr(H rho) = Σ H_ji rho_ij
    for r in range(rounds + 1):
        if r % every == 0:
            rho = v.reshape(d, d)
            out_r.append(r)
            out_F.append(float(np.real(gs.conj() @ rho @ gs)))
        v = S @ v
    return out_r, out_F


path = Path("data/step4_reference.jsonl")
path.write_text("")
for engine, Ns in (("exact", (2, 3, 4)), ("fast", (2, 3, 4, 5, 6))):
    for n in Ns:
        H, ops = models.mixed_field_ising(n), models.local_paulis(n)
        W = models.spectral_width(H)
        _, gs = trajectories.IsingChain(n).ground_state()
        for mode, wmax in (("[0, 4]", 4.0), ("[0, W]", W)):
            p = Params(alpha=ALPHA, sigma=SIGMA, beta=np.inf, omega_max=wmax, T_over_sigma=5.0, tau=TAU)
            S = protocol.channel(H, ops, p) if engine == "exact" else lindblad.channel(H, ops, p, exponentiate=n < 6)
            rounds = 1500 if mode == "[0, 4]" else 400 * max(n, 4)
            r, F = curve(S, H, gs, n, rounds)
            rec = dict(engine=engine, N=n, omega_mode=mode, omega_max=wmax, alpha=ALPHA, sigma=SIGMA, rounds=r, fidelity=F)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            hit = [ri for ri, fi in zip(r, F) if fi >= 0.5]
            print(f"{engine} N={n} {mode}: rounds to F>=0.5: {hit[0] if hit else None}, final F={F[-1]:.4f}", flush=True)
