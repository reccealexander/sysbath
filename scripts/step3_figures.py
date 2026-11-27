"""Step 3 figures from data/step3_*.jsonl.

Run from the repo root:  python3 -m scripts.step3_figures
Writes figures/step3_*.png and prints the safeguard table.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
N_RAMP = {2: "#86b6ef", 3: "#3987e5", 4: "#256abf", 5: "#104281", 6: "#0d366b"}  # sequential blue
INK, INK2, GRID, SURFACE = "#1f2429", "#5b6168", "#e4e3df", "#fcfcfb"
MODE_STYLE = {
    "uniform [0, W]": dict(color=BLUE, marker="o", ls="-", label="ω uniform on [0, W]"),
    "fixed 1.0": dict(color=ORANGE, marker="s", ls="--", label="ω fixed at 1.0"),
    "fixed 2.0": dict(color=AQUA, marker="^", ls=":", label="ω fixed at 2.0"),
}
WMAX_STYLE = {
    "uniform [0, W]": dict(color=BLUE, marker="o", ls="-", label="[0, W] (whole spectrum)"),
    "uniform [0, 4]": dict(color=BLUE, marker="s", ls="--", label="[0, 4]"),
    "uniform [0, 2]": dict(color=BLUE, marker="^", ls=":", label="[0, 2]"),
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 6, "font.size": 10, "legend.frameon": False,
})


def load(part):
    path = Path("data") / f"step3_{part}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def select(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return sorted(out, key=lambda r: r["sigma"])


def series(rows, key):
    x = np.array([r["sigma"] for r in rows], float)
    y = np.array([r[key] if r[key] is not None else np.nan for r in rows], float)
    return x, y


def plot_line(ax, rows, key, style, **extra):
    x, y = series(rows, key)
    finite = np.isfinite(y)
    ax.plot(x[finite], y[finite], mec=SURFACE, mew=1.5, **{**style, **extra})
    # mark points where mixing never happens (non-unique fixed point) along the top edge
    if (~finite).any():
        ax.plot(x[~finite], np.full((~finite).sum(), ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 1e4),
                ls="none", marker="x", color=style["color"], ms=7, clip_on=False)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11)


def fig_headline(rows, model, fname):
    """t_rel vs sigma, uniform vs fixed omega, small multiples over N; rows beta = 1, inf."""
    Ns = sorted({r["N"] for r in rows})
    fig, axs = plt.subplots(2, len(Ns), figsize=(3.4 * len(Ns), 6.6), sharex=True, sharey="row")
    for i, beta in enumerate([1.0, "inf"]):
        for j, n in enumerate(Ns):
            ax = axs[i, j]
            ax.set_yscale("log")
            ax.set_ylim(1, 1e5)
            for mode, st in MODE_STYLE.items():
                plot_line(ax, select(rows, model=model, N=n, beta=beta, omega=mode), "t_rel", st)
            title(ax, f"N = {n}, β = {'∞' if beta == 'inf' else 1}")
            if i == 1:
                ax.set_xlabel("filter width σ")
            if j == 0:
                ax.set_ylabel("relaxation time  α²/gap")
    axs[0, 0].legend(loc="upper left")
    fig.suptitle(f"{model}: does a random bath frequency keep mixing fast as the filter sharpens?  "
                 "(× = never mixes: several fixed points)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_accuracy(rows, model, fname):
    """Fixed-point error vs sigma with uniform omega, N as a blue ramp."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, beta in zip(axs, [1.0, "inf"]):
        for n, c in N_RAMP.items():
            sel = select(rows, model=model, N=n, beta=beta, omega="uniform [0, W]")
            if sel:
                plot_line(ax, sel, "fixed_point_error", dict(color=c, marker="o", ls="-", label=f"N = {n}"))
        ax.set(xscale="log", yscale="log", xlabel="filter width σ",
               ylabel="trace distance to target state")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        title(ax, "Gibbs state, β = 1" if beta == 1.0 else "ground state (β = ∞)")
        ax.legend(loc="lower left")
    fig.suptitle(f"{model}: accuracy of the fixed point (ω uniform on [0, W])", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_wmax(rows, model, n, fname):
    """Does a narrow omega range suffice? t_rel and error vs sigma for three ranges."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for mode, st in WMAX_STYLE.items():
        sel = select(rows, model=model, N=n, beta=1.0, omega=mode)
        plot_line(axs[0], sel, "t_rel", st)
        plot_line(axs[1], sel, "fixed_point_error", st)
    W = select(rows, model=model, N=n, beta=1.0, omega="uniform [0, W]")[0]["omega_max"]
    axs[0].set(yscale="log", xlabel="filter width σ", ylabel="relaxation time  α²/gap")
    axs[1].set(yscale="log", xlabel="filter width σ", ylabel="trace distance to Gibbs state")
    title(axs[0], "Mixing")
    title(axs[1], "Accuracy")
    axs[0].legend(loc="center right", title=f"ω range (W = {W:.1f})")
    fig.suptitle(f"{model}, N = {n}, β = 1: how wide must the ω range be?", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def safeguard_table(rows):
    if not rows:
        print("no safeguard data")
        return
    print("\nSafeguard (N = 3, mixed-field Ising, beta = 1): exact vs fast engine")
    print(f"{'omega':>15} {'sigma':>5} {'gap rel.diff':>12} {'D(fixed points)':>16} {'D(fast, Gibbs)':>15}")
    for r in sorted(rows, key=lambda r: (r["omega"], r["sigma"])):
        gd = abs(r["gap"] - r["exact_gap"]) / r["exact_gap"] if r["exact_gap"] > 1e-12 else float("nan")
        print(f"{r['omega']:>15} {r['sigma']:>5g} {gd:>12.2e} {r.get('engines_fixed_point_distance', float('nan')):>16.2e} "
              f"{r['fixed_point_error']:>15.2e}")


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    main = load("main") + load("n6")
    for model, tag in (("mixed-field Ising", "mfi"), ("TFIM (control)", "tfim")):
        rows = [r for r in main if r["model"] == model]
        if not rows:
            continue
        fig_headline([r for r in rows if r["N"] <= 5], model, out / f"step3_{tag}_mixing.png")
        fig_accuracy(rows, model, out / f"step3_{tag}_accuracy.png")
        fig_wmax(rows, model, 5, out / f"step3_{tag}_omega_range.png")
    safeguard_table(load("safeguard"))
    print("figures written to", out)
