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
| **Engines** (`sysbath/`) | |
| `protocol.py` | Exact engine: one round as a superoperator (Trotterised pulse, Kraus sum over the ancilla, exact average over couplings and ω) |
| `lindblad.py` | Fast engine: second-order effective Lindbladian built in the eigenbasis of H; also the Hahn et al. fixed-centre filter |
| `trajectories.py` | Pure-state trajectory engine (unravels each round; many trajectories propagated together) |
| `hahn_circuit.py` | Circuit-level Hahn et al. scheme (one ancilla per coupling, complex pulse), exact for small N |
| `analysis.py` | Fixed points, spectral gaps, exact mixing-time search |
| `models.py` | Mixed-field Ising, TFIM, XXZ, J1–J2 clusters, 1D Hubbard (Jordan–Wigner), coupling sets |
| `toy.py` | Perturbation-theory predictions for one system qubit (validation target) |
| **Experiments** (`scripts/`) | Each `*_scan.py` writes `data/*.jsonl`; each `*_figures.py` reads it and writes `figures/*.png` |
| `step1_figures.py` | Validation on one qubit |
| `compare_engines.py` | Fast vs exact engine side by side |
| `step3_scan.py` / `step3_figures.py` | Mixing and accuracy versus filter width σ |
| `step4_validate.py`, `step4_reference.py`, `step4_scan.py` / `step4_figures.py` | Trajectories: validation, references, scaling with N |
| `step5_scan.py` / `step5_figures.py` | Accuracy–cost trade-off (exact engine) |
| `step6_scan.py` / `step6_figures.py` | Versus the fixed-centre filter (effective Lindbladians) |
| `hahn_circuit_scan.py` / `hahn_circuit_figures.py` | Versus the Hahn et al. scheme at circuit level |
| `models_scan.py`, `trap_analysis.py` | Further models; trap states and the minimum ω range |
| **Tests** (`tests/`) | Every engine is checked against an independent one or against analytic results |
| **Visualizer** (`visualizer/`) | Interactive "quantum refrigerator" (`index.html` + `physics.js`), physics cross-checked against Python |

```bash
python3 -m pytest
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
- Cost: the fast engine avoids the Trotter loop over every ω and coupling, which is what makes N = 5–6 σ scans practical.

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
python3 -m scripts.step4_scan uniform4
python3 -m scripts.step4_scan uniformW
python3 -m scripts.step4_scan sigma
python3 -m scripts.step4_scan n10long && python3 -m scripts.step4_scan n12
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
| 12 | 1,500 | 125 | — | — |

- One local coupling acts per round, so total rounds carry a factor N; per site, the [0, 4] range grows slowly
  (71 → 115 for N = 4 → 10), while [0, W] grows roughly linearly because W ∝ N dilutes the useful ω window.
- N = 12 uses 32 trajectories (others 48). A longer N = 10 run reaches its plateau: fidelity 0.944 (N = 8: 0.947),
  1,970 rounds to fidelity 0.9.
- Energy-based measure (gentler than global fidelity): rounds until the energy error per site falls below 0.05 are
  450, 605, 965, 1,340, 1,775 for N = 4–12, i.e. 113, 101, 121, 134, 148 per site.
- σ-independence persists at N = 8 ([0, 4]): 1,020 / 845 / 770 rounds for σ = 1 / 2 / 4 (σ = 1 is slower only
  because its fixed point has lower fidelity, 0.77).

Figures: `figures/step4_curves.png`, `step4_scaling.png`, `step4_sigma.png`.

## Step 5 status: accuracy versus cost

```bash
python3 -m scripts.step5_scan n3 && python3 -m scripts.step5_scan n4
python3 -m scripts.step5_scan n3ext_alpha && python3 -m scripts.step5_scan n3ext_sigma && python3 -m scripts.step5_scan n4ext_alpha
python3 -m scripts.step5_figures
```

Exact engine (so α-dependent errors are included), mixed-field Ising N = 3 (full grid) and N = 4 (reduced),
ω on [0, 4], T = 5σ, σ ∈ [0.5, 12], α ∈ [0.025, 0.8]. Error budget: fixed-point error ≤ ε/2 and convergence to
within ε/2 of the fixed point (worst of five starts). Cost = rounds × 2T.

- **Error model (β = 1)**: fixed-point error ≈ a/σ² + c·α²/σ with c ≈ 0.021 at N = 3 — the α-dependent part
  *falls* with σ, unlike the α²σ² term in the paper's bound.
- **Cheapest settings use strong coupling**: optimal α ≈ 0.4–0.8 except at the smallest ε (β = 1, ε = 6e-4: α = 0.2,
  σ = 12). At β = ∞ the optimum sits at the largest α tested (0.8); the grid edge, not a measured optimum.
- **Cost scaling**: fitted cost ∝ ε^-1.1 (N = 3) and ε^-0.8 (N = 4, narrower range) for the Gibbs state, versus ε^-4
  implied by the paper's parameter choices; ground state ∝ ε^-0.3 (N = 3) and ε^-0.35 (N = 4), versus ε^-1.
  With the error model above, cost ~ (c/ε)·log(1/ε) is expected for β = 1, consistent with the fit.

Figures: `figures/step5_error.png`, `figures/step5_cost.png`.

## Step 6 status: versus the fixed-centre filter of Hahn et al.

```bash
python3 -m scripts.step6_scan && python3 -m scripts.step6_figures
```

`lindblad.kms_generator` builds the dissipative Lindbladian with Hahn, Parameswaran & Placke's Gaussian filter
f̂(x) = exp(−βx/4 − σ²x²/8) (detailed balance built in; centre fixed near x = −β/σ², width ~2/σ; no bath
frequency to sweep it). Compared with the protocol's generator on the same model, couplings and averaging over
couplings, β = 1, N = 2–6. "Matched norm" rescales the filter to the protocol's total envelope weight.

| N = 5, relaxation time | σ = 0.5 | 1 | 1.5 | 2 | ≥ 3 |
|---|---|---|---|---|---|
| protocol, ω on [0, 4] | 11.8 | 7.6 | 6.1 | 5.7 | 5.5 |
| Hahn et al. filter | 15.9 | 18.7 | 1.5×10³ | 6.1×10⁵ | never mixes |

- The fixed-centre filter reproduces the exponential growth with σ that Hahn et al. report; by σ = 3 the state
  space splits (several fixed points) for N ≥ 3. Matching the normalisation changes this only by O(1) factors.
- **Correction (see the circuit-level comparison below):** the dissipative-only model understates the accuracy of
  Hahn et al.'s scheme. With its physical coherent term, the circuit reaches fixed-point errors ~1e-3 already at
  σ ≤ 1. The mixing conclusion stands; the accuracy comparison in this section does not.
- Caveats: effective Lindbladians (dissipative part) rather than either circuit; Hahn et al. use one ancilla per
  coupling (a sum over couplings) — here both are averaged, which only rescales time. Generator relaxation times
  differ from Step 3's channel values at small σ (e.g. N = 5, σ = 0.5: 11.8 vs 5.7) because the channel's free
  evolution is omitted; they agree within ~3% for σ ≥ 2.

Figures: `figures/step6_mixing.png`, `figures/step6_accuracy.png`.

## Circuit-level comparison with Hahn et al.

```bash
python3 -m scripts.step5_scan n2 && python3 -m scripts.hahn_circuit_scan && python3 -m scripts.hahn_circuit_figures
```

`hahn_circuit.py` implements their cycle: 3N ancillas (one per single-site Pauli) coupled simultaneously, complex
Gaussian pulse f(t) ∝ exp[−(2/σ²)(t + iβ/4)²] on [−3σ, 3σ], no ancilla Hamiltonian, all ancillas reset. Exact for
N ≤ 4 (16 qubits) by propagating only the 2^N inputs. At weak coupling it matches its effective Lindbladian
(relaxation within ~15% at σ = 1.5); its fixed point is much closer to the Gibbs state than the dissipative-only model.

- **Mixing** still slows exponentially with σ: N = 4, J = 0.1: relaxation time 2.9, 14.6, 1.0×10³, 2.0×10⁵, 3.1×10⁷
  at σ = 0.5, 1, 1.5, 2, 2.5.
- **Accuracy** is limited by the coupling J, not σ (~1e-3 at σ ≤ 1), so at moderate accuracy the scheme is cheaper:

| N = 3, target ε | Hahn circuit (3N ancillas) | protocol circuit (1 ancilla) |
|---|---|---|
| 2e-2 | 348 | 2,200 |
| 6e-3 | 1,730 | 6,680 |
| 2e-3 | 5,430 | 28,600 |
| 6e-4 | 189,000 | 132,000 |

  (total simulation time; grid optimum over σ and coupling.) The protocol wins at high accuracy, and the crossover
  moves to lower accuracy as N grows (N = 4, ε = 6e-4: 2.7×10⁶ for the Hahn circuit). Per ancilla, the protocol is
  competitive or better throughout.

Figures: `figures/hahn_circuit_mixing.png`, `figures/hahn_circuit_cost.png`.

## Further models

```bash
python3 -m scripts.models_scan main && python3 -m scripts.models_scan range && python3 -m scripts.models_scan big
python3 -m scripts.trap_analysis
```

XXZ chain, frustrated J1–J2 clusters (2×2, 2×3) and 1D Hubbard (L = 2, 3; couplings c, c†), fast engine, α = 0.05.

- **β = 1:** σ-independent mixing with ω uniform on [0, W] holds for every model up to 6 qubits (e.g. 6-qubit
  relaxation times at σ = 1 / 4 / 8: XXZ 18.3 / 18.5 / 18.5, J1–J2 2×3 51 / 52.3 / 52.3, Hubbard L = 3
  44.6 / 46.1 / 46.2); fixed ω collapses in every model.
- **β = ∞: random ω is not sufficient on its own.** Hubbard with c, c† and the J1–J2 2×2 cluster stop mixing at
  large σ even with ω on [0, W]. With a sharp filter only energy-lowering jumps survive, and some states cannot
  lower their energy with any single coupling: the half-filled triplets of Hubbard (removing or adding one electron
  always costs energy), and, for J1–J2, states in degenerate levels. Adding two-body couplings (hopping c_i†c_j;
  nearest-neighbour Pauli pairs) restores σ-independent mixing in both (Hubbard 20 → 29, J1–J2 24 → 34 for σ = 0.5 → 8).
- **Minimum ω range** is model-dependent (σ = 4: XXZ ≈ 2, Hubbard ≈ 3, mixed-field Ising ≈ 4, J1–J2 2×2 ≈ 6) and is
  predicted by a jump graph built from the spectrum and coupling matrix elements alone (smallest ω_max for which every
  eigenstate is connected; β = ∞: can reach the ground state downhill). Exception: exactly degenerate levels (J1–J2 at β = ∞).

## Next

Write-up and public release. Candidate directions are listed in the project notes (not part of this repository).
