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

## Step 2 status: many-body models and a fast engine

- `sysbath/models.py`: mixed-field Ising (Hahn et al. parameters g = 0.9045, h = 0.809), TFIM, XXZ; couplings {X_i, Y_i, Z_i}.
- `sysbath/lindblad.py`: one round as U_S(T) e^{α²L} U_S(T), with L the second-order effective Lindbladian
  (dissipator only), built in the eigenbasis of H. Exact truncated-Gaussian filter (Faddeeva closed form).
- Agreement with the exact engine (N = 2, 3): fixed points within ~1e-5, gaps within ~0.5% at α = 0.05, and the
  difference falls as α² (higher-order terms). The α-independent residual scales with the exact engine's
  Trotter step, so the omitted Lamb shift is below ~1e-6 (fixed point) and ~4e-5 (relative gap) here.
- Safeguard during Step 3 (N = 3, σ up to 10): gap difference grows to 1.3% at σ = 10, α = 0.05 and drops 4×
  when α is halved, so it is the expected higher-order effect. The Lamb shift is not implemented.
- Speed: N = 5 in ~2 s per point, N = 6 in ~70 s (dense eigenvalues dominate).

## Step 3 status: mixing versus filter width

```bash
python3 -m scripts.step3_scan main && python3 -m scripts.step3_scan n6 && python3 -m scripts.step3_scan safeguard
python3 -m scripts.step3_figures
```

720 points (2 models × N = 2–5 × β ∈ {1, ∞} × 5 ω modes × 9 σ) plus an N = 6 subset; α = 0.05.
Metric: relaxation time α²/gap (Lindblad-time units); trace-distance mixing time t_mix(0.01) agrees.

| Finding | Evidence |
|---|---|
| **H1 holds**: with ω uniform on [0, W], mixing does not slow as σ grows | mixed-field Ising N = 5, β = 1: α²/gap = 18.5 (σ = 0.5) → 19.5 (σ = 10); N = 6: 23.6 → 23.7 (σ = 1–8); same for β = ∞ and the TFIM control |
| **H2 holds**: with fixed ω, mixing collapses | fixed ω = 1: α²/gap rises from ~10² to ~10⁷ by σ = 2; at β = ∞ the state space splits (several fixed points) for σ ≥ 2 |
| **H3 holds, better than the bound**: fixed-point error ∝ 1/σ² at β = 1 | N = 5: 7.7e-2, 2.1e-2, 5.4e-3, 1.3e-3, 2.2e-4 at σ = 0.5, 1, 2, 4, 10; at β = ∞ it falls as a Gaussian in σ to ~1e-11 |
| **An O(1) ω range suffices** for mixed-field Ising if wide enough | [0, 4] mixes σ-independently and ~3.5× faster than [0, W] at N = 5; [0, 2] fails (mixing collapses), while it works for the TFIM |

Figures: `figures/step3_mfi_mixing.png` (headline), `step3_mfi_accuracy.png`, `step3_mfi_omega_range.png`, and TFIM versions.

## Step 4 status: scaling with system size (trajectories)

```bash
python3 -m scripts.step4_validate          # trajectories vs exact channel, N = 3
python3 -m scripts.step4_reference         # superoperator reference curves, N = 2-6
python3 -m scripts.step4_scan uniform4     # ~25 min
python3 -m scripts.step4_scan uniformW     # ~1 h
python3 -m scripts.step4_scan sigma        # ~15 min
python3 -m scripts.step4_figures
```

`sysbath/trajectories.py` unravels each round into pure states (sample coupling, ω and ancilla state; evolve;
measure the ancilla). 48 trajectories are propagated together with a second-order Trotter step for H.
Validated against the exact channel (N = 2–3, within statistical error); threshold-crossing times carry
±15–20% sampling noise at 48 trajectories (repeat seeds at N = 4: 200–285 rounds vs exact 255).

Setting: mixed-field Ising, β = ∞, σ = 2, α = 0.2, start |0…0⟩. Rounds to ensemble ground-state fidelity 0.5:

| N | ω on [0, 4] | per site | ω on [0, W] | per site |
|---|---|---|---|---|
| 4 | 285 | 71 | 550 | 138 |
| 6 | 525 | 88 | 1,395 | 233 |
| 8 | 845 | 106 | 3,110 | 389 |
| 10 | 1,150 | 115 | > 4,000 (F = 0.25 at 4,000) | > 400 |

- One local coupling acts per round, so total rounds carry a factor N; per site, the [0, 4] range grows slowly
  (71 → 115 for N = 4 → 10), while [0, W] grows roughly linearly because W ∝ N dilutes the useful ω window.
- σ-independence persists at N = 8 ([0, 4]): 1,020 / 845 / 770 rounds for σ = 1 / 2 / 4 (σ = 1 is slower only
  because its fixed point has lower fidelity, 0.77).

Figures: `figures/step4_curves.png`, `step4_scaling.png`, `step4_sigma.png`.

## Step 5 (next)

Accuracy–cost trade-off: for target accuracy ε, choose σ and α to minimise total Hamiltonian simulation time
(rounds × 2T); compare with the paper's parameter choices.
