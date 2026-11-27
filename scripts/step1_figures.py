"""Step-1 validation figure: toy model (1 system qubit + 1 ancilla), simulation vs prediction.

Run from the repo root:  python3 -m scripts.step1_figures
Writes figures/step1_checks.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sysbath import toy
from sysbath.protocol import Params, channel, fixed_point, gibbs, spectral_gap, trace_distance

NU = 1.0
H = toy.hamiltonian(NU)
BASE = {"alpha": 0.05, "sigma": 4.0, "beta": 1.0, "omega_max": 2.0}

# reference palette, light mode (categorical slots 1-3 + text inks)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 8, "font.size": 10, "legend.frameon": False,
})


def params(**kw):
    return Params(**{**BASE, **kw})


def sim(**kw):
    p = params(**kw)
    return p, channel(H, [toy.X], p)


def sim_marker(ax, x, y, color, label):
    ax.plot(x, y, "o", color=color, mec=SURFACE, mew=2, label=label, zorder=3)


fig, axs = plt.subplots(2, 3, figsize=(14, 8.2))
fig.suptitle("Step 1: one system qubit + one ancilla. Markers = simulation, lines = golden-rule prediction",
             x=0.01, ha="left", fontsize=12)

# (a) fixed-point error vs sigma
ax = axs[0, 0]
sig = np.array([1, 1.5, 2, 3, 4, 6, 8])
err_sim, err_pred = [], []
for s in sig:
    p, S = sim(sigma=s)
    err_sim.append(trace_distance(fixed_point(S), gibbs(H, 1.0)))
    r = toy.predicted_ratio(NU, p)
    pe = r / (1 + r)
    err_pred.append(abs(pe - gibbs(H, 1.0)[1, 1].real))
ax.plot(sig, err_pred, color=BLUE, label="prediction")
sim_marker(ax, sig, err_sim, BLUE, "simulation")
ax.set(xscale="log", yscale="log", xlabel="envelope width σ", ylabel="trace distance to Gibbs state",
       title="(a) Fixed point → Gibbs as σ grows")
ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
ax.minorticks_off()
ax.text(4.2, err_sim[4] * 1.6, "∝ 1/σ²", color=INK2)
ax.legend(loc="lower left")

# (b) gap vs sigma: uniform w vs fixed w (negative control)
ax = axs[0, 1]
sig_b = np.array([1, 1.5, 2, 3, 4, 6, 8])
for kw, color, name in (({}, BLUE, "uniform ω on [0, 2]"), ({"omega_fixed": 1.2}, ORANGE, "fixed ω = 1.2")):
    gs, gp = [], []
    for s in sig_b:
        p, S = sim(sigma=s, **kw)
        gs.append(spectral_gap(S))
        gp.append(toy.predicted_gap(NU, p))
    ax.plot(sig_b, gp, color=color)
    sim_marker(ax, sig_b, gs, color, name)
ax.set(yscale="log", xlabel="envelope width σ", ylabel="spectral gap per round",
       title="(b) Random ω keeps mixing fast")
ax.legend(loc="lower left")

# (c) gap vs alpha
ax = axs[0, 2]
alphas = np.array([0.0125, 0.025, 0.05, 0.1, 0.2])
gs = [spectral_gap(sim(alpha=a)[1]) for a in alphas]
ax.plot(alphas, np.pi * alphas**2 / BASE["omega_max"], color=BLUE, label="π α² / ω_max")
sim_marker(ax, alphas, gs, BLUE, "simulation")
ax.set(xscale="log", yscale="log", xlabel="coupling α", ylabel="spectral gap per round",
       title="(c) Gap ∝ α² (weak coupling)")
ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
ax.minorticks_off()
ax.legend(loc="upper left")

# (d) zero temperature: residual excited population vs sigma
ax = axs[1, 0]
sig_d = np.array([0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4])
pred = []
for s in sig_d:
    r = toy.predicted_ratio(NU, params(sigma=s, beta=np.inf))
    pred.append(r / (1 + r))
ax.plot(sig_d, pred, color=BLUE, label="prediction (T → ∞)")
for ratio, color, size in ((8.0, AQUA, 11), (5.0, BLUE, 6)):  # smaller on top so both show
    pe = [fixed_point(sim(sigma=s, beta=np.inf, T_over_sigma=ratio)[1])[1, 1].real for s in sig_d]
    ax.plot(sig_d, np.maximum(pe, 1e-17), "o", color=color, ms=size, mec=SURFACE, mew=1.5,
            label=f"simulation, T = {ratio:g}σ", zorder=3)
ax.set(yscale="log", ylim=(1e-16, 1), xlabel="envelope width σ", ylabel="excited population at fixed point",
       title="(d) β = ∞: heating tail ~ exp(−2σ²ν²)")
ax.legend(loc="lower left")

# (e) truncation floor vs T/sigma
ax = axs[1, 1]
rat = np.array([3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7])
pe = np.array([fixed_point(sim(sigma=4.0, beta=np.inf, T_over_sigma=r)[1])[1, 1].real for r in rat])
fit = pe[2] * np.exp(-(rat**2 - rat[2] ** 2) / 2)
ax.plot(rat, fit, color=BLUE, label="∝ exp(−(T/σ)²/2)")
sim_marker(ax, rat, pe, BLUE, "simulation, σ = 4")
ax.set(yscale="log", xlabel="cutoff T / σ", ylabel="excited population at fixed point",
       title="(e) β = ∞ floor set by the pulse cutoff")
ax.legend(loc="lower left")

# (f) fixed point vs temperature
ax = axs[1, 2]
betas = np.linspace(0.25, 3, 8)
ratio_sim = []
for b in betas:
    rho = fixed_point(sim(sigma=8.0, beta=b)[1])
    ratio_sim.append(rho[1, 1].real / rho[0, 0].real)
bb = np.linspace(0.2, 3.1, 100)
ax.plot(bb, np.exp(-bb * NU), color=BLUE, label="Boltzmann e^(−βν)")
sim_marker(ax, betas, ratio_sim, BLUE, "simulation, σ = 8")
ax.set(yscale="log", xlabel="inverse temperature β", ylabel="p_e / p_g at fixed point",
       title="(f) Fixed point tracks the Gibbs state")
ax.set_yticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
ax.minorticks_off()
ax.legend(loc="lower left")

for ax in axs.flat:
    ax.title.set_fontsize(11)
    ax.title.set_horizontalalignment("left")
    ax.title.set_position((0, 1.02))

fig.text(0.01, 0.005, "ν = 1, α = 0.05, ω_max = 2, β = 1, T = 5σ, τ = 0.05 unless noted. "
         "Prediction = second-order (Fermi golden rule) rates, see sysbath/toy.py.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "step1_checks.png", dpi=150)
print("wrote", out / "step1_checks.png")
