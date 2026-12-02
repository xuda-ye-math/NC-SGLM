"""Log-log figure of the numerical bias against the step size h, one panel per table of table.py, from saved data only.

    python3 plot_bias.py results/run_T4.0e+08_..._P2_4 results/run_T4.0e+08_..._P4_8 results/run_T4.0e+08_..._P8_16 [tests=f,g,...] [ylim=-19,-7]

The arguments are the run directories, pooled as in table.py; a table none of whose configurations is in the runs has no
panel, so the three runs of run_T4e8.sh give the panels of 4, 8 and 16 evaluations per step. Each curve is a method of
the table: the largest absolute bias over the selected test functions of the model.toml of the first run, or over the
test functions of the option tests=f,g,..., with error bars and a shaded band of two standard errors, in the colours,
markers and line styles of plot.py. The panels share the vertical range from 2^lo to 2^hi with the exponents of the
option ylim=lo,hi (-19,-7 without it); the horizontal range is exactly from h = 2^-4 to 2^-1, with a tick at every step
size of the runs, a fractional exponent written as a fraction (2^{-5/2}). The legend of the four methods is at the lower
right of the first panel. Writes figures/bias.pdf and figures/bias.png.
"""

import os
import sys
import tomllib

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from plot import DPI, STYLE
from table import TABLES, ordered, pool


def main(args):
    rundirs = [a for a in args if "=" not in a]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    lo, hi = (int(v) for v in opts.get("ylim", "-19,-7").split(","))
    stats, _ = pool(rundirs)
    with open(os.path.join(rundirs[0], "model.toml"), "rb") as f:
        tests = opts["tests"].split(",") if "tests" in opts else tomllib.load(f)["selected"]
    hexps = sorted({k[2] for k in stats})
    present = {k[:2] for k in stats}
    tables = [(title, configs) for title, configs in TABLES if present.intersection(configs)]

    fig, axes = plt.subplots(1, len(tables), figsize=(7.8, 3.5), sharey=True, squeeze=False, constrained_layout=True)
    for ax, (title, configs) in zip(axes[0], tables):
        for m, P in ordered(configs):
            # the points (h, |bias|, two standard errors), without the step sizes not run or with diverged chains
            hs, ys, es = [], [], []
            for k in hexps:
                ss = [stats.get((m, P, k, t)) for t in tests]
                if any(s is None or s[3] > 0 for s in ss):
                    continue
                s = max(ss, key=lambda s: abs(s[0]))
                hs.append(2.0 ** -k)
                ys.append(abs(s[0]))
                es.append(2 * s[1])
            col, mk, ls = STYLE[m]
            # the band of two standard errors around the curve, its lower edge kept inside the positive vertical range
            ax.fill_between(hs, [max(y - e, 2.0 ** lo) for y, e in zip(ys, es)], [y + e for y, e in zip(ys, es)],
                            color=col, alpha=0.2, linewidth=0)
            ax.errorbar(hs, ys, yerr=es, color=col, marker=mk, linestyle=ls, markersize=5, linewidth=1.5,
                        capsize=2.5, elinewidth=1.0, label=m)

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
        ax.set_title(f"{title.split(': ')[1].split()[0]} evaluations per step")
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("numerical bias")
    axes[0][0].legend(loc="lower right")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "bias")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".pdf", dpi=DPI)
    fig.savefig(out + ".png", dpi=DPI)
    print(f"wrote {out}.pdf and {out}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
