# sysbath

Numerics for the single-ancilla system-bath protocol of Ding, Zhan, Preskill & Lin,
*Simple and efficient end-to-end quantum thermal and ground state preparation*
(Nature Physics 2026, [arXiv:2508.05703](https://arxiv.org/abs/2508.05703)).

**Project goal:** test whether random bath frequencies ω avoid the exponential-in-σ
mixing slowdown that Hahn, Parameswaran & Placke ([arXiv:2505.22816](https://arxiv.org/abs/2505.22816))
observed for the mixed-field Ising chain.

## Layout

| Path | What |
|---|---|
| `sysbath/protocol.py` | One round of the protocol as an exact superoperator (averaged over couplings and ω), plus fixed point, spectral gap, Gibbs state, trace distance |
| `sysbath/toy.py` | Golden-rule (2nd-order perturbation theory) predictions for 1 system qubit + 1 ancilla |
| `tests/test_toy.py` | Step-1 validation: simulation vs prediction |
| `scripts/step1_figures.py` | Makes `figures/step1_checks.png` |
| `visualizer/index.html` + `physics.js` | Interactive "quantum refrigerator" (open in a browser, no server needed) |
| `tests/test_visualizer_physics.py` | Checks the visualizer's JS physics against the Python code (needs node) |

```bash
python3 -m pytest              # ~1 s
python3 -m scripts.step1_figures
```

## Visualizer

```bash
open visualizer/index.html                     # or add ?run&preset=uneven to autostart
```

3,000 copies of the protocol run in parallel on a small system (qubit, 3, 5 or 6 levels).
Panels: copy populations vs predicted fixed point vs Gibbs state; the Gaussian energy
window at this round's ω over the system's gaps; the pulse envelope; and distance to the
Gibbs state vs round with the predicted curve. Rates are golden-rule (populations only);
for the qubit they match `sysbath/toy.py` to 1e-6 (see the test).

Things to try: shrink σ and watch the fixed-point error floor rise; switch ω to *Fixed*
and raise σ on the five-level system to see mixing stall; tick zero temperature.

## Step 1 status: simulator validated on the toy model

Setup: system |g⟩ (energy 0), |e⟩ (energy ν = 1), coupling A = X, ω uniform on [0, 2].

| Check | Prediction | Result |
|---|---|---|
| Fixed point vs σ | golden-rule detailed balance; → Gibbs as σ grows | agrees to < 0.1%; error ∝ 1/σ² (paper's β/σ bound is worst case) |
| Gap vs σ (uniform ω) | π α² / ω_max, independent of σ | agrees to < 0.1% for σ ≥ 2 |
| Gap vs α | ∝ α² | agrees; slight sub-α² at α = 0.2 (higher-order terms) |
| β = ∞ | excited population ~ exp(−2σ²ν²) (counter-rotating heating) | agrees until a floor set by the pulse cutoff |
| Pulse cutoff at ±T | — | floor ∝ exp(−(T/σ)²/2): truncating the Gaussian is an abrupt edge; at T = 8σ the floor drops to the α-dependent higher-order level |
| Negative control: fixed ω = 1.2 | gap ∝ σ exp(−2σ²(ω−ν)²) | collapses exponentially in σ², as predicted |

Takeaway for later: `T_over_sigma = 5` is fine at finite temperature but limits
ground-state accuracy to ~1e-7; use ≥ 6–8 for β = ∞ studies.

Derive the golden-rule rates yourself (Griffiths Ch. 11) and check them against
`sysbath/toy.py` — the docstring lists the four processes.

## Step 2 (next)

Mixed-field Ising chain H = Σ Z_i Z_{i+1} + g X_i + h Z_i with Hahn et al.'s
parameters (g = 0.9045, h = 0.809, β = 1), couplings {X_i, Y_i, Z_i}.
Exact superoperator for N ≤ 4–5 (cost grows as 4^N), then pure-state trajectories.
Plot mixing time vs σ for uniform ω vs fixed ω.
