"""Step 4 validation: trajectory ensemble vs exact one-round channel (N = 3).

Run from the repo root:  python3 -m scripts.step4_validate
"""
import time

import numpy as np

from sysbath import models, protocol, trajectories
from sysbath.protocol import Params

N, K, ROUNDS = 3, 2000, 300
p = Params(alpha=0.2, sigma=1.0, beta=np.inf, omega_max=4.0, T_over_sigma=5.0, tau=0.05)
chain = trajectories.IsingChain(N)
H = models.mixed_field_ising(N)
assert np.allclose(H.diagonal().real.reshape((2,) * N), chain.diagonal())

t = time.time()
S = protocol.channel(H, models.local_paulis(N), p)
E0, gs = chain.ground_state()
rho = np.zeros((2**N, 2**N), complex); rho[0, 0] = 1
exact = {}
for r in range(ROUNDS + 1):
    if r % 25 == 0:
        exact[r] = (np.trace(H @ rho).real, np.real(gs.conj() @ rho @ gs))
    rho = (S @ rho.reshape(-1)).reshape(2**N, 2**N)
print(f"exact channel: {time.time() - t:.1f}s")

t = time.time()
res = trajectories.run(chain, p, K, ROUNDS, every=25)
print(f"trajectories ({K}): {time.time() - t:.1f}s\n")
print(" round   E_exact   E_traj   |  F_exact  F_traj ± se")
for r, e, f, se in zip(res["rounds"], res["energy"], res["fidelity"], res["fidelity_se"]):
    print(f" {r:5d}  {exact[r][0]:8.4f}  {e:8.4f}   |  {exact[r][1]:.4f}  {f:.4f} ± {se:.4f}")
