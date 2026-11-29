"""Fast (second-order, dissipator-only) engine vs exact engine, side by side.

Run from the repo root:  python3 -m scripts.compare_engines
"""
import numpy as np, time
from sysbath import toy, models, lindblad, protocol
from sysbath.protocol import Params, fixed_point, spectral_gap, gibbs, trace_distance

def compare(H, ops, label, sigmas=(1,2,4), alphas=(0.05,0.025), beta=1.0, wmax=None):
    wmax = wmax or models.spectral_width(H)
    print(f"\n== {label}: d={H.shape[0]}, |ops|={len(ops)}, w_max={wmax:.3f}, beta={beta}")
    print(" sigma alpha |  D(fix_exact,fix_fast)  D(exact,Gibbs)  D(fast,Gibbs) | gap_exact   gap_fast   rel.diff | t_exact t_fast")
    for s in sigmas:
        for a in alphas:
            p = Params(alpha=a, sigma=s, beta=beta, omega_max=wmax)
            t=time.time(); Se = protocol.channel(H, ops, p); te=time.time()-t
            t=time.time(); Sf = lindblad.channel(H, ops, p); tf=time.time()-t
            re, rf = fixed_point(Se), fixed_point(Sf); G = gibbs(H, beta)
            ge, gf = spectral_gap(Se), spectral_gap(Sf)
            print(f" {s:5g} {a:5g} |  {trace_distance(re,rf):.3e}            {trace_distance(re,G):.3e}       {trace_distance(rf,G):.3e}   | {ge:.4e} {gf:.4e} {abs(gf-ge)/ge:.2e} | {te:6.2f}s {tf:5.2f}s")

compare(toy.hamiltonian(1.0), [toy.X], "toy qubit (A=X)", wmax=2.0)
compare(models.mixed_field_ising(2), models.local_paulis(2), "mixed-field Ising N=2")
compare(models.mixed_field_ising(3), models.local_paulis(3), "mixed-field Ising N=3", sigmas=(1,2,4), alphas=(0.05,0.025))
