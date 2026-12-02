"""Log-log figure of the RMSE or of the numerical bias against the step size h for one table of table.py, from saved
data only.

    python3 plot.py P2_4 results/run_T4.0e+08_multi10_xsin1.0_sig1.0_seed1_P2_4 [results/... ...] [tests=f,g,...] [ylim=-15,-7] [quantity=bias]

The first argument is the name of the table (P2_4, P4_8 or P8_16 in TABLES of table.py) or its number (1, 2 or 3), the
others are the run directories, pooled as in table.py. Each curve is a method of the table, with error bars and a shaded band of two standard errors
in its colour: with quantity=rmse
(the default), the RMSE of table.py over the selected test functions of the model.toml of the first run, or over the
test functions of the option tests=f,g,...; with quantity=bias, the largest absolute bias over these test functions.
Colours and markers of the SGLM-Paper figures
(SGLM-Codes/evaluate_coefficients/plot_bias.py): SGLD blue, SGLM red; the RC methods solid, the others dashed; the
figure has no legend, and the batch sizes are those of TABLES. The vertical range runs from 2^lo to 2^hi with the
exponents of the option ylim=lo,hi; without it, the range, the same for every table, runs from the power of 2 below a
quarter of the smallest value of all tables to the power of 2 above the largest upper end of their error bars. The
horizontal range is exactly from h = 2^-4 to 2^-1, with a tick at every step size of the runs, a fractional exponent
written as a fraction (2^{-5/2}). Writes figures/<quantity>_<name>.pdf and figures/<quantity>_<name>.png, <name> the
name of the table.
"""

import math
import os
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from table import TABLES, pool, pool_rmse

plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 12, "axes.titlesize": 13,
    "legend.fontsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "mathtext.fontset": "cm", "font.family": "serif",
})

STYLE = {
    "SGLD": ("#4C72B0", "o", "--"),
    "RC-SGLD": ("#4C72B0", "o", "-"),
    "SGLM": ("#C44E52", "v", "--"),
    "RC-SGLM": ("#C44E52", "v", "-"),
}
DPI = 400


def main(which, args):
    rundirs = [a for a in args if "=" not in a]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    quantity = opts.get("quantity", "rmse")
    if quantity not in ("rmse", "bias"):
        raise ValueError(f"unknown quantity {quantity}: use rmse or bias")
    names = [t.split(":")[0] for t, _ in TABLES]
    title, configs = TABLES[names.index(which) if which in names else int(which) - 1]
    name = title.split(":")[0]
    stats, _ = pool(rundirs)
    with open(os.path.join(rundirs[0], "model.toml"), "rb") as f:
        tests = opts["tests"].split(",") if "tests" in opts else tomllib.load(f)["selected"]
    hexps = sorted({k[2] for k in stats})
    rs = pool_rmse(rundirs, tests)[0] if quantity == "rmse" else None

    # the points (h, value, two standard errors) of one configuration, without the step sizes with diverged chains
    def points(m, P):
        hs, ys, es = [], [], []
        for k in hexps:
            if quantity == "rmse":
                s = rs.get((m, P, k))
                if s is None or s[3] > 0:
                    continue
                y, e = s[0], 2 * s[1]
            else:
                ss = [stats.get((m, P, k, t)) for t in tests]
                if any(s is None or s[3] > 0 for s in ss):
                    continue
                s = max(ss, key=lambda s: abs(s[0]))
                y, e = abs(s[0]), 2 * s[1]
            hs.append(2.0 ** -k)
            ys.append(y)
            es.append(e)
        return hs, ys, es

    # the vertical range: the exponents of the option ylim, or the same range for every table from the points of all
    # tables
    if "ylim" in opts:
        lo, hi = (int(v) for v in opts["ylim"].split(","))
    else:
        every = [points(m, P) for _, cs in TABLES for m, P in cs]
        lo = math.floor(math.log2(min(y for _, ys, _ in every for y in ys) / 4))
        hi = math.ceil(math.log2(max(y + e for _, ys, es in every for y, e in zip(ys, es))))

    fig, ax = plt.subplots(figsize=(3.2, 3.5), constrained_layout=True)
    for m, P in configs:
        hs, ys, es = points(m, P)
        col, mk, ls = STYLE[m]
        # the band of two standard errors around the curve, its lower edge kept inside the positive vertical range
        ax.fill_between(hs, [max(y - e, 2.0 ** lo) for y, e in zip(ys, es)], [y + e for y, e in zip(ys, es)],
                        color=col, alpha=0.2, linewidth=0)
        ax.errorbar(hs, ys, yerr=es, color=col, marker=mk, linestyle=ls, markersize=5, linewidth=1.5,
                    capsize=2.5, elinewidth=1.0)

    # a tick at every step size, the exponent written as an integer or as a fraction with denominator 2
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks([2.0 ** -k for k in hexps])
    ax.set_xticklabels([rf"$2^{{-{int(k)}}}$" if k == int(k) else rf"$2^{{-{round(2 * k)}/2}}$" for k in hexps])
    ax.minorticks_off()
    ax.set_xlim(2.0 ** -4, 2.0 ** -1)
    # the vertical range, with a tick at every power of 2
    ax.set_ylim(2.0 ** lo, 2.0 ** hi)
    ax.yaxis.set_major_locator(LogLocator(base=2, numticks=30))
    ax.set_xlabel(r"$h$")
    ax.set_ylabel("RMSE" if quantity == "rmse" else "numerical bias")
    ax.set_title(f"{title.split(': ')[1].split()[0]} evaluations per step")
    ax.grid(True, color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", f"{quantity}_{name}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".pdf", dpi=DPI)
    fig.savefig(out + ".png", dpi=DPI)
    print(f"wrote {out}.pdf and {out}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
