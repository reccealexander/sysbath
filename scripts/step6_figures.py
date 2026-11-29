"""Step 6 figures: the protocol versus the fixed-centre filter of Hahn et al.

Run from the repo root:  python3 -m scripts.step6_figures
"""

import json
from pathlib import Path

import numpy as np

from scripts.step3_figures import SURFACE, plt  # shared style

STYLE = {
    "protocol, ω on [0, 4]": dict(color="#2a78d6", marker="o", ls="-"),
    "protocol, ω on [0, W]": dict(color="#2a78d6", marker="o", ls="--", mfc="none"),
    "protocol, ω fixed at 1.0": dict(color="#eb6834", marker="s", ls="--"),
    "Hahn et al. filter": dict(color="#1baf7a", marker="^", ls="-"),
    "Hahn et al. filter, matched norm": dict(color="#1baf7a", marker="^", ls=":", mfc="none"),
}
YMAX = 1e7


def load():
    return [json.loads(line) for line in Path("data/step6.jsonl").read_text().splitlines()]


def series(rows, n, scheme, key):
    sel = sorted([r for r in rows if r["N"] == n and r["scheme"] == scheme], key=lambda r: r["sigma"])
    return np.array([r["sigma"] for r in sel], float), np.array([r[key] for r in sel], float)


def fig_mixing(rows, fname):
    Ns = sorted({r["N"] for r in rows})
    fig, axs = plt.subplots(1, len(Ns), figsize=(3.3 * len(Ns), 4.2), sharey=True)
    for ax, n in zip(axs, Ns):
        for scheme, st in STYLE.items():
            x, y = series(rows, n, scheme, "t_rel")
            if not len(x):
                continue
            ok = np.isfinite(y) & (y < YMAX)
            ax.plot(x[ok], y[ok], mec=SURFACE, mew=1, ms=6, label=scheme, **st)
            if (~ok).any():  # disconnected (several fixed points) or beyond the axis
                ax.plot(x[~ok], np.full((~ok).sum(), YMAX), ls="none", marker="x", color=st["color"], ms=7, clip_on=False)
        ax.set(yscale="log", ylim=(1, YMAX), xlabel="filter width σ")
        ax.set_title(f"N = {n}", loc="left", fontsize=11)
    axs[0].set_ylabel("relaxation time (Lindblad units)")
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle("Mixed-field Ising, β = 1: random-ω protocol versus fixed-centre filter (× = never mixes or > 10⁷)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_accuracy(rows, n, fname):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for scheme in ("protocol, ω on [0, 4]", "Hahn et al. filter"):
        x, y = series(rows, n, scheme, "fixed_point_error")
        ok = np.isfinite(y)
        ax.plot(x[ok], y[ok], mec=SURFACE, mew=1, label=scheme, **STYLE[scheme])
    ax.set(xscale="log", yscale="log", xlabel="filter width σ", ylabel="trace distance to Gibbs state")
    ax.set_title(f"N = {n}: accuracy where each scheme still mixes", loc="left", fontsize=11)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rows = load()
    Path("figures").mkdir(exist_ok=True)
    fig_mixing(rows, "figures/step6_mixing.png")
    fig_accuracy(rows, 5, "figures/step6_accuracy.png")
    sig = [0.5, 1, 2, 4, 10]
    for n in sorted({r["N"] for r in rows}):
        print(f"\nN = {n}: relaxation time at sigma = {sig}")
        for scheme in STYLE:
            x, y = series(rows, n, scheme, "t_rel")
            if len(x):
                vals = [f"{y[list(x).index(s)]:9.3g}" if s in x else "        -" for s in sig]
                print(f"  {scheme:34s} " + " ".join(vals))
