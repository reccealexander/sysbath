"""Step 5 figures: accuracy and the cheapest settings for a target accuracy.

Run from the repo root:  python3 -m scripts.step5_figures
Reads data/step5_n3.jsonl and data/step5_n4.jsonl; writes figures/step5_*.png; prints the optimum table.

Cost model: the final state must be within eps of the target. We spend half the budget on the fixed point
(fixed-point error <= eps/2) and half on convergence (within eps/2 of the fixed point, from the worst
starting state). Total Hamiltonian simulation time = rounds x 2T, with T = 5 sigma.
"""

import json
from pathlib import Path

import numpy as np

from scripts.step3_figures import INK2, SURFACE, plt  # shared style

BETA_COLOR = {1.0: "#2a78d6", "inf": "#eb6834"}
BETA_LABEL = {1.0: "Gibbs state, β = 1", "inf": "ground state, β = ∞"}
N_STYLE = {3: dict(marker="o", ls="-"), 4: dict(marker="s", ls="--")}
ALPHA_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def load(part):
    p = Path("data") / f"step5_{part}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def optimum(rows, beta, eps_conv):
    best = None
    for r in rows:
        if r["beta"] != beta or not np.isfinite(r["fixed_point_error"]) or r["fixed_point_error"] > eps_conv:
            continue
        rounds = r["rounds"][str(eps_conv)]
        if not np.isfinite(rounds):
            continue
        cost = rounds * 2 * r["T"]
        if best is None or cost < best["cost"]:
            best = dict(cost=cost, sigma=r["sigma"], alpha=r["alpha"], rounds=rounds, err=r["fixed_point_error"])
    return best


def fig_error(rows, fname):
    alphas = sorted({r["alpha"] for r in rows})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, beta in zip(axs, [1.0, "inf"]):
        for a, c in zip(alphas, ALPHA_RAMP[-len(alphas):]):
            sel = sorted([r for r in rows if r["beta"] == beta and r["alpha"] == a], key=lambda r: r["sigma"])
            ax.plot([r["sigma"] for r in sel], [r["fixed_point_error"] for r in sel], color=c, marker="o",
                    mec=SURFACE, mew=1, label=f"α = {a:g}")
        ax.set(xscale="log", yscale="log", xlabel="filter width σ", ylabel="trace distance to target")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_title(BETA_LABEL[beta], loc="left", fontsize=11)
    axs[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Exact engine, mixed-field Ising N = 3, ω on [0, 4]: accuracy depends on σ and, at large σ, on α",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_cost(data, eps_list, fname):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    table = []
    for n, rows in data.items():
        for beta in (1.0, "inf"):
            opt = [(2 * e, optimum(rows, beta, e)) for e in eps_list]
            opt = [(eps, o) for eps, o in opt if o is not None]
            if not opt:
                continue
            eps = np.array([e for e, _ in opt])
            st = dict(color=BETA_COLOR[beta], mec=SURFACE, mew=1, label=f"N = {n}, {BETA_LABEL[beta]}", **N_STYLE[n])
            axs[0].plot(eps, [o["cost"] for _, o in opt], **st)
            axs[1].plot(eps, [o["sigma"] for _, o in opt], **st)
            axs[2].plot(eps, [o["alpha"] for _, o in opt], **st)
            for e, o in opt:
                table.append((n, beta, e, o))
    # paper-prescription scaling (our arithmetic from its informal parameter choices), anchored at eps = 0.06
    e = np.array([6e-2, 6e-5])
    for beta, power, txt in ((1.0, 4, "ε⁻⁴ (paper's thermal choices)"), ("inf", 1, "ε⁻¹ (paper's ground-state choices)")):
        anchor = optimum(data[3], beta, 3e-2)
        if anchor:
            axs[0].plot(e, anchor["cost"] * (e / e[0]) ** (-power), color=INK2, ls=":" if power == 4 else "-.",
                        lw=1.2, label=txt)
    axs[0].set(xscale="log", yscale="log", xlabel="target accuracy ε (trace distance)", ylabel="total simulation time (rounds × 2T)")
    axs[1].set(xscale="log", yscale="log", xlabel="target accuracy ε", ylabel="optimal σ")
    axs[2].set(xscale="log", yscale="log", xlabel="target accuracy ε", ylabel="optimal α")
    for ax, t in zip(axs, ["Cheapest total time", "Best filter width", "Best coupling"]):
        ax.invert_xaxis()
        ax.set_title(t, loc="left", fontsize=11)
    axs[0].set_ylim(3e2, 1e7)
    axs[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Accuracy–cost trade-off (exact engine; grid optimum; ε → smaller to the right)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return table


def slope(table, n, beta, lo=6e-2, hi=6e-5):
    pts = [(e, o["cost"]) for nn, b, e, o in table if nn == n and b == beta and hi <= e <= lo]
    if len(pts) < 3:
        return float("nan")
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


if __name__ == "__main__":
    data = {3: load("n3") + load("n3ext_alpha") + load("n3ext_sigma"), 4: load("n4") + load("n4ext_alpha")}
    data = {n: r for n, r in data.items() if r}
    eps_list = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
    Path("figures").mkdir(exist_ok=True)
    fig_error([r for r in data[3] if r["alpha"] in (0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6)], "figures/step5_error.png")
    table = fig_cost(data, eps_list, "figures/step5_cost.png")
    print(f"{'N':>2} {'beta':>4} {'eps':>8} {'time':>10} {'sigma':>6} {'alpha':>6} {'rounds':>8} {'fp err':>9}")
    for n, beta, e, o in table:
        print(f"{n:>2} {str(beta):>4} {e:8.0e} {o['cost']:10.3g} {o['sigma']:6g} {o['alpha']:6g} {o['rounds']:8.0f} {o['err']:9.2e}")
    for n in data:
        for beta in (1.0, "inf"):
            print(f"N={n} beta={beta}: fitted cost ~ eps^{slope(table, n, beta):.2f}")
