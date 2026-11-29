"""Step 4 figures: ground-state preparation versus system size.

Run from the repo root:  python3 -m scripts.step4_figures
Reads data/step4_*.jsonl, writes figures/step4_*.png, prints the scaling table.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.step3_figures import INK2, SURFACE, plt  # noqa: F401  (shared rcParams)

N_RAMP = {2: "#86b6ef", 3: "#6da7ec", 4: "#5598e7", 5: "#3987e5", 6: "#2a78d6", 8: "#1c5cab", 10: "#104281", 12: "#0d366b"}
MODE_STYLE = {"[0, W]": dict(marker="o", ls="-"), "[0, 4]": dict(marker="s", ls="--")}
MODE_LABEL = {"[0, W]": "ω on [0, W] (whole spectrum)", "[0, 4]": "ω on [0, 4]"}


def load(name):
    p = Path("data") / f"step4_{name}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def rounds_to(rec, target=0.5):
    F = np.array(rec["fidelity"])
    hit = np.nonzero(F >= target)[0]
    return rec["rounds"][hit[0]] if hit.size else np.nan


def fig_curves(ref, traj, fname):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, mode in zip(axs, ["[0, 4]", "[0, W]"]):
        for rec in ref:
            if rec["engine"] == "fast" and rec["omega_mode"] == mode:
                ax.plot(rec["rounds"], rec["fidelity"], color=N_RAMP[rec["N"]], lw=1.5)
        for rec in traj:
            if rec["omega_mode"] == mode and rec["sigma"] == 2.0:
                r, F, se = (np.array(rec[k]) for k in ("rounds", "fidelity", "fidelity_se"))
                sl = slice(None, None, 6)
                ax.errorbar(r[sl], F[sl], yerr=se[sl], fmt="o", ms=4, color=N_RAMP[rec["N"]],
                            mec=SURFACE, mew=1, elinewidth=1, label=f"N = {rec['N']}")
        ax.set(xlabel="round", ylim=(0, 1.02))
        ax.set_title(MODE_LABEL[mode], loc="left", fontsize=11)
        ax.axhline(0.5, color=INK2, lw=1, ls=":")
    axs[0].set_ylabel("ground-state fidelity (ensemble average)")
    handles = [plt.Line2D([], [], color=N_RAMP[n], marker="o", ls="-", label=f"N = {n}") for n in N_RAMP]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Ground-state preparation from |0…0⟩: lines = second-order engine (N ≤ 6), markers = trajectories ± 1 s.e.",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_scaling(ref, traj, fname):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = []
    for mode in ["[0, 4]", "[0, W]"]:
        st = MODE_STYLE[mode]
        for source, recs, kw in (
            ("fast engine", [r for r in ref if r["engine"] == "fast" and r["omega_mode"] == mode], dict(mfc="none")),
            ("trajectories", [r for r in traj if r["omega_mode"] == mode and r["sigma"] == 2.0], dict()),
        ):
            recs = sorted(recs, key=lambda r: r["N"])
            if not recs:
                continue
            N = np.array([r["N"] for r in recs])
            R = np.array([rounds_to(r) for r in recs], float)
            rows += [(mode, source, n, r) for n, r in zip(N, R)]
            lab = f"{MODE_LABEL[mode]}, {source}"
            axs[0].plot(N, R, color="#2a78d6", ms=7, label=lab, **{**st, **kw})
            axs[1].plot(N, R / N, color="#2a78d6", ms=7, label=lab, **{**st, **kw})
            # runs that never reached F = 0.5: lower bound at the last simulated round
            for r in recs:
                if np.isnan(rounds_to(r)):
                    lb = r["rounds"][-1]
                    for ax, y in ((axs[0], lb), (axs[1], lb / r["N"])):
                        ax.plot(r["N"], y, marker="^", color="#2a78d6", ms=9, ls="none")
                        ax.annotate(f"> {y:,.0f}", (r["N"], y), xytext=(6, -3), textcoords="offset points",
                                    fontsize=9, color=INK2)
    axs[0].set(xlabel="system size N", ylabel="rounds to reach fidelity 0.5", yscale="log")
    axs[1].set(xlabel="system size N", ylabel="rounds per site (rounds / N)", yscale="log")
    axs[0].set_title("Total rounds", loc="left", fontsize=11)
    axs[1].set_title("Rounds per site: one coupling acts per round", loc="left", fontsize=11)
    for ax in axs:
        ax.set_xticks([2, 4, 6, 8, 10, 12])
    axs[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Mixed-field Ising, β = ∞, σ = 2, α = 0.2: how preparation time grows with N", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return rows


def fig_sigma(recs, fname):
    if not recs:
        return
    ramp = {1.0: "#86b6ef", 2.0: "#2a78d6", 4.0: "#0d366b"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for rec in sorted(recs, key=lambda r: r["sigma"]):
        r, F, se = (np.array(rec[k]) for k in ("rounds", "fidelity", "fidelity_se"))
        ax.plot(r, F, color=ramp[rec["sigma"]], label=f"σ = {rec['sigma']:g}")
        ax.fill_between(r, F - se, F + se, color=ramp[rec["sigma"]], alpha=0.15, lw=0)
    ax.set(xlabel="round", ylabel="ground-state fidelity", ylim=(0, 1.02))
    ax.set_title("N = 8, ω on [0, 4]: σ = 2 and 4 coincide; σ = 1 levels off lower (less accurate fixed point)", loc="left", fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def rounds_to_energy(rec, per_site=0.05):
    """Rounds until the ensemble energy error per site, (E - E0)/N, drops below `per_site`."""
    dE = (np.array(rec["energy"]) - rec["E0"]) / rec["N"]
    hit = np.nonzero(dE <= per_site)[0]
    return rec["rounds"][hit[0]] if hit.size else np.nan


def energy_table(traj):
    print(f"\nEnergy-based measure (trajectories, omega on [0, 4], sigma = 2): rounds until (E - E0)/N <= threshold")
    print(f"{'N':>3} {'0.1':>7} {'0.05':>7} {'0.02':>7}   per site (0.05)")
    for rec in sorted([r for r in traj if r["omega_mode"] == "[0, 4]" and r["sigma"] == 2.0], key=lambda r: r["N"]):
        v = [rounds_to_energy(rec, t) for t in (0.1, 0.05, 0.02)]
        print(f"{rec['N']:>3} " + " ".join(f"{x:7.0f}" for x in v) + f"   {v[1] / rec['N']:8.1f}")


if __name__ == "__main__":
    ref = load("reference")
    longer = {r["N"]: r for r in load("n10long") + load("n12")}  # longer / larger runs replace shorter ones
    traj = [r for r in load("uniform4") if r["N"] not in longer] + list(longer.values()) + load("uniformW")
    Path("figures").mkdir(exist_ok=True)
    fig_curves(ref, traj, "figures/step4_curves.png")
    rows = fig_scaling(ref, traj, "figures/step4_scaling.png")
    fig_sigma(load("sigma"), "figures/step4_sigma.png")
    print(f"{'omega':>8} {'source':>13} {'N':>3} {'rounds to F>=0.5':>17} {'per site':>9}")
    for mode, source, n, r in rows:
        print(f"{mode:>8} {source:>13} {n:>3} {r:>17.0f} {r / n:>9.1f}")
    energy_table(traj)
