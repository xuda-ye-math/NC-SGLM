"""Figure of the bias of the posterior means against the simulation time, at one number of gradient evaluations per
step, from saved data only.

    python plot_bias.py 384
    python plot_bias.py 192 ylim=-10,-6

For E evaluations per step, h = 2^-9 and T = 10^5: the left panel, titled NC-SGLM (P = E/2), shows RC-SGLM, SC-SGLM,
IC-SGLM, CC-SGLM with P = E/2 and SGLM with P = E, the right panel, titled NC-SGLD (P = E), RC-SGLD, SC-SGLD, IC-SGLD,
CC-SGLD and SGLD with P = E, each panel in this order, with the colours of the NC-SGLM figures
(../gaussian_mixture/plot.py, ../verify_coefficient/plot_bias.py): RC red, SC blue, IC orange, CC green, and no
correction in black and dashed, the same in both panels; one legend below the panels names RC, SC, IC, CC and no
correction, in a row.
results/{tag}_trace.csv of run.jl gives, at 500 checkpoints, the bias of the means of the coordinates over all chains in
units of the NUTS standard deviations; a curve shows the largest |bias| over the coordinates in the units of the
coordinates (times the NUTS standard deviations of data/nuts_reference/moments.toml), on a linear time axis and a
vertical axis in base 2 shared by the two panels, from 2^lo to 2^hi with the exponents of the option ylim=lo,hi, or
without it from the power of 2 below the smallest value to the power of 2 above the largest, with a tick and a grid line
at every power of 2, in the fonts of ../gaussian_mixture/plot.py. Writes figures/bias_E{E}.pdf and .png.
"""

import os
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

# the fonts of gaussian_mixture/plot.py
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 12, "axes.titlesize": 13,
    "legend.fontsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "mathtext.fontset": "cm", "font.family": "serif",
})

DPI = 400
KH = 9
TSTR = "1e5"
PANELS = (("NC-SGLM", ["RC-SGLM", "SC-SGLM", "IC-SGLM", "CC-SGLM", "SGLM"]),
          ("NC-SGLD", ["RC-SGLD", "SC-SGLD", "IC-SGLD", "CC-SGLD", "SGLD"]))
LABELS = ["RC", "SC", "IC", "CC", "no correction"]
# red, blue, orange, green of the NC-SGLM figures, and black dashed
COLORS = ["#C44E52", "#4C72B0", "#DD8452", "#55A868", "black"]
STYLES = ["-", "-", "-", "-", "--"]


def tag(scheme, E):
    P = E // 2 if scheme.endswith("-SGLM") else E
    return f"{scheme.lower().replace('-', '_')}_P{P}_h{KH}_T{TSTR}"


def trace(dir, tag, sd):
    A = np.loadtxt(os.path.join(dir, "results", f"{tag}_trace.csv"), delimiter=",", skiprows=1)
    bias = np.abs(A[:, 5:5 + len(sd)]) * sd
    return A[:, 0], bias.max(axis=1)


def main(args):
    E = int([a for a in args if "=" not in a][0])
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(dir, "data", "nuts_reference", "moments.toml"), "rb") as f:
        sd = np.sqrt(np.diag(np.array(tomllib.load(f)["cov"])))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.06)
    ymin, ymax = np.inf, 0.0
    for ax, (title, schemes), P in zip(axes, PANELS, (E // 2, E)):
        for i, s in enumerate(schemes):
            t, b = trace(dir, tag(s, E), sd)
            ax.plot(t, b, linestyle=STYLES[i], linewidth=1.3, color=COLORS[i], label=LABELS[i])
            ymin, ymax = min(ymin, b.min()), max(ymax, b.max())
        ax.set_xlim(0, t[-1])
        ticks = np.linspace(0, t[-1], 5)
        ax.set_xticks(ticks)
        ax.set_xticklabels([rf"${x:g}$" for x in ticks])
        ax.set_xlabel(r"time duration $Nh$")
        ax.set_title(rf"{title} ($P = {P}$)")
    # the shared vertical axis in base 2, a tick and a grid line at every power of 2
    for ax in axes:
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(LogLocator(base=2, numticks=30))
        ax.minorticks_off()
        ax.grid(True, which="major", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    if "ylim" in opts:
        lo, hi = (int(v) for v in opts["ylim"].split(","))
        axes[0].set_ylim(2.0 ** lo, 2.0 ** hi)
    else:
        axes[0].set_ylim(2.0 ** np.floor(np.log2(ymin)), 2.0 ** np.ceil(np.log2(ymax)))
    axes[0].set_ylabel("maximal bias")
    # one legend for both panels, below them in a row
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(LABELS), frameon=False, handlelength=1.5,
               columnspacing=1.2)

    out = os.path.join(dir, "figures", f"bias_E{E}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".pdf", dpi=DPI, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=DPI, bbox_inches="tight")
    print(f"wrote {out}.pdf and {out}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
