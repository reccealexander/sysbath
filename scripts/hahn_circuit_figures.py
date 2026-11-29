"""Figures: circuit-level Hahn et al. scheme versus the protocol (both exact circuits, beta = 1).

Run from the repo root:  python3 -m scripts.hahn_circuit_figures
Reads data/hahn_circuit.jsonl and data/step5_n{2,3,4}*.jsonl; writes figures/hahn_circuit_*.png; prints tables.
Same error budget for both: fixed-point error <= eps/2, converge to within eps/2. Cost = cycles x cycle time
(Hahn: 6 sigma, 3N ancillas; protocol: 10 sigma, 1 ancilla).
"""

import json
from pathlib import Path

import numpy as np

from scripts.step3_figures import SURFACE, plt  # shared style

EPS_CONV = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
HAHN, PROTO = "#1baf7a", "#2a78d6"
N_STYLE = {2: dict(marker="^", ls=":"), 3: dict(marker="o", ls="-"), 4: dict(marker="s", ls="--")}


def jl(name):
    p = Path("data") / name
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def protocol_rows(n):
    parts = {2: ["step5_n2.jsonl"], 3: ["step5_n3.jsonl", "step5_n3ext_alpha.jsonl", "step5_n3ext_sigma.jsonl"],
             4: ["step5_n4.jsonl", "step5_n4ext_alpha.jsonl"]}[n]
    return [r for p in parts for r in jl(p) if r["beta"] == 1.0]


def best(rows, eps, time_key):
    out = None
    for r in rows:
        err = r["fixed_point_error"]
        rounds = r["rounds"][str(eps)]
        if not (np.isfinite(err) and err <= eps and np.isfinite(rounds)):
            continue
        cost = rounds * time_key(r)
        if out is None or cost < out["cost"]:
            out = dict(cost=cost, sigma=r["sigma"], coupling=r.get("alpha", r.get("J")), rounds=rounds, err=err)
    return out


def fig_mixing(hahn, fname):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for n in (2, 3, 4):
        for J, ls in ((0.1, "-"), (0.3, "--")):
            sel = sorted([r for r in hahn if r["N"] == n and r["J"] == J], key=lambda r: r["sigma"])
            x = [r["sigma"] for r in sel]
            y = [r["t_rel_scaled"] for r in sel]
            ax.plot(x, y, color=HAHN, ls=ls, marker=N_STYLE[n]["marker"], mec=SURFACE, mew=1,
                    label=f"Hahn circuit, N = {n}, J = {J}")
        prot = sorted([r for r in protocol_rows(n) if r["alpha"] == 0.2], key=lambda r: r["sigma"])
        ax.plot([r["sigma"] for r in prot], [0.04 / r["gap"] for r in prot], color=PROTO,
                marker=N_STYLE[n]["marker"], mec=SURFACE, mew=1, label=f"protocol circuit, N = {n}, α = 0.2")
    ax.set(yscale="log", xlabel="filter width σ", ylabel="relaxation time (coupling² × cycles)", xlim=(0.4, 4.2))
    ax.set_title("Exact circuits, mixed-field Ising, β = 1", loc="left", fontsize=11)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_cost(hahn, fname):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    table = []
    for n in (2, 3, 4):
        h = [r for r in hahn if r["N"] == n]
        p = protocol_rows(n)
        for rows, color, tkey, lab in ((h, HAHN, lambda r: r["cycle_time"], "Hahn circuit"),
                                       (p, PROTO, lambda r: r["T"] * 2, "protocol circuit")):
            pts = [(2 * e, best(rows, e, tkey)) for e in EPS_CONV]
            pts = [(e, b) for e, b in pts if b]
            table += [(n, lab, e, b) for e, b in pts]
            if pts:
                ax.plot([e for e, _ in pts], [b["cost"] for _, b in pts], color=color, mec=SURFACE, mew=1,
                        label=f"{lab}, N = {n}", **N_STYLE[n])
    ax.set(xscale="log", yscale="log", xlabel="target accuracy ε", ylabel="total simulation time")
    ax.invert_xaxis()
    ax.set_title("Cheapest time to reach accuracy ε (grid optimum)", loc="left", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return table


if __name__ == "__main__":
    hahn = jl("hahn_circuit.jsonl")
    fig_mixing(hahn, "figures/hahn_circuit_mixing.png")
    table = fig_cost(hahn, "figures/hahn_circuit_cost.png")
    print(f"{'N':>2} {'scheme':>17} {'eps':>7} {'time':>10} {'sigma':>6} {'coupling':>8} {'cycles':>8} {'fp err':>9}")
    for n, lab, e, b in table:
        print(f"{n:>2} {lab:>17} {e:7.0e} {b['cost']:10.3g} {b['sigma']:6g} {b['coupling']:8g} {b['rounds']:8.0f} {b['err']:9.2e}")
