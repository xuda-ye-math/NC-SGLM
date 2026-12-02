"""Figure of the coefficient of h^2 in the numerical bias against the step size h, from the saved tables only.

    python plot_bias.py uniform
    python plot_bias.py nonuniform_a0.5_b2

Reads the tables of RC-SGLM for P = 4, 8, 16 under the noise NOISE (see NOISES) and
tables/lm_bias_T2.0e+08_seed1.csv (written by lm_full.jl). One panel in the style of a panel of
SGLM-Codes/evaluate_coefficients/plot_bias.py: for RC-SGLM at each batch size P and for LM, the estimate
(pi_h(f) - pi(f)) / h^2 against h from 2^-1 to 2^-4, solid with markers, error bars and a shaded band of two standard errors, and its limit
(K^LM + K^SG/P for RC-SGLM, K^LM for LM) as a dashed line of the same colour; LM in black. The batch sizes P, and LM, are written in the colours of their curves, beside the right ends. The title is that
of NOISES, and the vertical range is the default of matplotlib. Writes figures/bias_NOISE.pdf and figures/bias_NOISE.png.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 13, "axes.titlesize": 15,
    "legend.fontsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "mathtext.fontset": "cm", "font.family": "serif",
})

HERE = Path(__file__).resolve().parent
DPI = 400
# the figure shows h = 2^(-k/2) for k >= KMIN, that is, from 2^-1 to 2^-4
KMIN = 2
# for each noise: the table of RC-SGLM at the batch size P (written by rc_sglm_uniform.jl for the uniform noise and by
# rc_sglm_nonuniform.jl for eta(x) = 1 + 0.5 cos(2x)) and the title
NOISES = {
    "uniform": ("rcsglm_bias_uniform_P{P}_sigma1.0_T2.0e+08_seed1.csv", "uniform Gaussian noise"),
    "nonuniform_a0.5_b2": ("rcsglm_bias_nonuniform_a0.5_b2_P{P}_T2.0e+08_seed1.csv", "nonuniform Gaussian noise"),
}
LM_TABLE = "lm_bias_T2.0e+08_seed1.csv"
# legend order: P = 4, 8, 16, then LM (P = None); RC-SGLM at P = 4 in the red and marker of RC-SGLM in the RMSE
# figures (gaussian_mixture/plot.py), LM in black
CURVES = [
    (r"$P = 4$", 4, "#C44E52", "v"),
    (r"$P = 8$", 8, "#DD8452", "s"),
    (r"$P = 16$", 16, "#55A868", "D"),
    ("LM", None, "black", "o"),
]
# the smallest vertical distance, in points, between the labels at the right ends of the curves
LABEL_GAP = 15
LABEL_SIZE = 14


def h_label(k):
    """Tick label of h = 2^(-k/2)."""
    return rf"$2^{{-{k // 2}}}$" if k % 2 == 0 else rf"$2^{{-{k}/2}}$"


def spread(ys, gap):
    """Positions as close as possible to the sorted values ys with neighbours at least gap apart."""
    ts = list(ys)
    for _ in range(200):
        for i in range(1, len(ts)):
            d = gap - (ts[i] - ts[i - 1])
            if d > 0:
                ts[i - 1] -= d / 2
                ts[i] += d / 2
    return ts


def main(noise):
    pattern, title = NOISES[noise]
    fig, ax = plt.subplots(figsize=(4.4, 3.6), constrained_layout=True)
    handles = []
    ends = []
    ks = set()
    for label, P, col, mk in CURVES:
        with open(HERE / "tables" / (LM_TABLE if P is None else pattern.format(P=P))) as f:
            rows = sorted((r for r in csv.DictReader(f) if int(r["k"]) >= KMIN), key=lambda r: float(r["h"]))
        h = [float(r["h"]) for r in rows]
        y = [float(r["bias_over_h2"]) for r in rows]
        e = [2 * float(r["se_over_h2"]) for r in rows]
        limit = float(rows[0]["limit"] if "limit" in rows[0] else rows[0]["K_LM"])
        # the band of two standard errors around the curve, as in gaussian_mixture/plot.py
        ax.fill_between(h, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)], color=col, alpha=0.2,
                        linewidth=0)
        # not clipped, so that the markers at the ends of the horizontal range are drawn whole
        ax.errorbar(h, y, yerr=e, color=col, marker=mk, markersize=5, linewidth=1.5, capsize=2.5, elinewidth=1.0,
                    clip_on=False, zorder=3)
        ends.append((y[-1], h[-1], label, col))
        ax.axhline(limit, color=col, linestyle="--", linewidth=1.2)
        ks |= {int(r["k"]) for r in rows}
        handles.append(Line2D([], [], color=col, marker=mk, markersize=5, linewidth=1.5, label=f"{label}, evaluated"))
        handles.append(Line2D([], [], color=col, linestyle="--", linewidth=1.2, label=f"{label}, exact"))
    ks = sorted(ks)
    ax.set_xscale("log", base=2)
    ax.set_xlim(2.0 ** (-ks[-1] / 2), 2.0 ** (-ks[0] / 2))
    ax.set_xticks([2.0 ** (-k / 2) for k in ks])
    ax.set_xticklabels([h_label(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"$h^2$ coefficient")
    ax.set_title(title)
    ax.grid(True, color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)

    # the batch size, or LM, written beside the right end of its curve, in its colour, as the step sizes are written
    # on the curves of SRK-Codes/Convergence/long-time/plot_weak.py; labels of ends closer than LABEL_GAP points are
    # moved apart vertically, in the order of the ends
    fig.canvas.draw()
    ends.sort()
    pts = [ax.transData.transform((x, y))[1] * 72 / fig.dpi for y, x, _, _ in ends]
    for (y, x, label, col), p, t in zip(ends, pts, spread(pts, LABEL_GAP)):
        ax.annotate(label, xy=(x, y), xytext=(6, t - p), textcoords="offset points", color=col, fontsize=LABEL_SIZE,
                    ha="left", va="center", annotation_clip=False)

    # the extension is appended, not substituted, since the noise label may contain a dot (a0.5)
    out = HERE / "figures" / f"bias_{noise}"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(f"{out}.pdf", dpi=DPI)
    fig.savefig(f"{out}.png", dpi=DPI)
    print(f"wrote {out}.pdf and {out}.png")


if __name__ == "__main__":
    main(sys.argv[1])
