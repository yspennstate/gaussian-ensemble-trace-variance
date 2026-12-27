"""Draws the five figures from data/*.npz into ../figures/."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ensembles import F

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#84b9f3", "#257de0", "#0e3d7e"]            # ordinal blue: small, middle, large N
C_GOE, C_GUE, C_GSE = "#257de0", "#f47230", "#00b894"
LIMIT = "#f47230"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 10,
})
META = {"CreationDate": None}


def load(name):
    return np.load("data/%s.npz" % name)


def save(fig, name):
    fig.savefig("../figures/%s.pdf" % name, metadata=META, bbox_inches="tight")
    fig.savefig("data/%s.png" % name, dpi=130, bbox_inches="tight")
    plt.close(fig)


NAMES = {"goe": "GOE", "gue": "GUE", "gse": "GSE"}

# 1. variance against t
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.45), sharey=True)
mc = load("mc")
for ax, (key, beta) in zip(axes, (("goe", 1), ("gue", 2), ("gse", 4))):
    d = load("curves_goe_t" if key == "goe" else "curves_%s" % key)
    for N, col in zip((4, 16, 64), RAMP):
        ax.plot(d["t%d" % N], d["v%d" % N], color=col, label="$N=%d$" % N)
    ax.errorbar(mc["t"], mc["v%d" % beta], yerr=2 * mc["se%d" % beta], fmt="o", ms=4.2, mfc="none",
                mec=LIMIT, ecolor=LIMIT, mew=1.0, elinewidth=0.8, label="$N=16$, sim.", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 260)
    ax.set_title(NAMES[key])
    ax.set_xlabel("$t$")
axes[0].set_ylim(5e-3, 150)
axes[0].set_ylabel(r"$V^{\beta}_N(t)$")
axes[0].legend(loc="lower right", fontsize=8, handlelength=1.4)
fig.tight_layout(w_pad=0.6)
save(fig, "fig_variance")

# 2. rescaled variance and limit
lim = load("limits")
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.45), sharey=True)
for ax, (key, beta) in zip(axes, (("goe", 1), ("gue", 2), ("gse", 4))):
    for N, col in zip((8, 32, 128), RAMP):
        d = load("curves_goe_%d" % N if key == "goe" else "curves_%s" % key)
        ax.plot(d["s%d" % N], d["r%d" % N], color=col, label="$N=%d$" % N, lw=1.2)
    ax.plot(lim["s"], lim["F%d" % beta], color=LIMIT, lw=1.3, ls=(0, (3, 2)) if beta == 1 else "-",
            label="limit", zorder=4)
    ax.set_title(NAMES[key] + {1: ": prediction", 2: ": known limit", 4: ": proved limit"}[beta])
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel("$s=t/N$")
axes[0].set_ylabel(r"$V^{\beta}_N(sN)/N$")
handles, labels = axes[2].get_legend_handles_labels()
axes[2].legend(handles, labels, loc="lower right", fontsize=8, handlelength=1.6)
axes[0].plot([], [])
axes[0].legend([axes[0].lines[3]], ["heuristic"], loc="lower right", fontsize=8, handlelength=1.8)
fig.tight_layout(w_pad=0.6)
save(fig, "fig_rescaled")

# 3. symplectic limit near the critical time
d = load("cusp")
fig, ax = plt.subplots(figsize=(5.2, 2.9))
for N, col in zip((32, 128, 512), RAMP):
    ax.plot(d["s%d" % N], d["r%d" % N], color=col, lw=1.2, label="$N=%d$" % N)
ax.plot(d["s"], d["F4"], color=LIMIT, label=r"limit $\Phi_4(s)$", zorder=4)
ax.axvline(2, color=MUTED, lw=0.8, ls=(0, (2, 2)))
ax.annotate("$s=2$", xy=(2, 1.005), xytext=(1.945, 1.005), ha="right", va="bottom", color=MUTED, fontsize=9)
ax.set_xlim(1.5, 2.6)
ax.set_xlabel("$s=t/N$")
ax.set_ylabel(r"$V^{4}_N(sN)/N$")
ax.legend(loc="upper left", fontsize=9)
save(fig, "fig_cusp")

# 4. error at the critical time
d = load("error")
N = d["N"].astype(float)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(N, d["gse"], "o-", color=C_GSE, ms=5, mec="white", mew=0.8)
ax.plot(N, d["gue"], "s-", color=C_GUE, ms=5, mec="white", mew=0.8)
ax.plot(N, 0.282 * N ** (-1 / 3.0) * 1.6, ls=(0, (4, 3)), color=MUTED, lw=0.9)
ax.plot(N, 0.030 / N / 1.8, ls=(0, (4, 3)), color=MUTED, lw=0.9)
ax.set_xscale("log")
ax.set_yscale("log")
ax.text(64, 0.033, r"GSE: $\Phi_4(2)-V^4_N(2N)/N$", fontsize=9, ha="center", va="top")
ax.text(90, 1.4e-3, r"GUE: $1-V^2_N(2N)/N$", fontsize=9, ha="left", va="bottom")
ax.text(N[-1], 0.282 * N[-1] ** (-1 / 3.0) * 2.5, r"slope $N^{-1/3}$", ha="right", color=MUTED, fontsize=9)
ax.text(N[-1], 0.030 / N[-1] / 3.2, r"slope $N^{-1}$", ha="right", color=MUTED, fontsize=9)
ax.set_ylim(5e-6, 0.6)
ax.set_xlabel("$N$")
ax.set_ylabel("distance to the limit")
save(fig, "fig_error")

# 5. largest ratio V/t
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for key, col, mark in (("goe", C_GOE, "o"), ("gue", C_GUE, "s"), ("gse", C_GSE, "D")):
    d = load("sup_%s" % key)
    ax.plot(d["N"], d["sup"], mark + "-", color=col, ms=4.6, mec="white", mew=0.7)
ax.axhline(4 / np.pi, color=MUTED, lw=0.9, ls=(0, (4, 3)))
ax.axhline(F(4, 2.0) / 2, color=MUTED, lw=0.9, ls=(0, (1, 2)))
ax.text(1.0, 4 / np.pi + 0.015, r"$4/\pi$", color=MUTED, fontsize=9)
ax.text(1.0, F(4, 2.0) / 2 + 0.018, r"$\Phi_4(2)/2$", color=MUTED, fontsize=9)
ax.text(32, 1.205, "GOE", fontsize=9, ha="center")
ax.text(48, 0.595, "GUE", fontsize=9, ha="center")
ax.text(32, 0.708, "GSE", fontsize=9, ha="center")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
ax.set_ylim(0.4, 1.4)
ax.set_xlabel("$N$")
ax.set_ylabel(r"largest $V^{\beta}_N(t)/t$ on the grid")
save(fig, "fig_sup")
