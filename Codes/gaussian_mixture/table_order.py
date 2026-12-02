"""Table of the fitted orders of the numerical bias, one row for every table of table.py (4, 8 and 16 stochastic gradients
per step) and one column for every method in the order RC-SGLM, SGLM, RC-SGLD, SGLD, from saved data only.

    python3 table_order.py results/run_T4.0e+08_..._P2_4 results/run_T4.0e+08_..._P4_8 results/run_T4.0e+08_..._P8_16 [tests=f]

The arguments are the run directories, pooled as in table.py; a table none of whose configurations is in the runs is
skipped. The fitted order of a method is the slope of the least squares line, without weights, of log2 |bias| against
log2 h over all step sizes of the runs, with the bias of table.py with quantity=bias for the single test function of the
option tests=f, or the single selected test function of the model.toml of the first run. Prints the table and writes it
to tables/<run directory names joined by +>_tests-<f>_order.md.
"""

import math
import os
import sys
import tomllib

from table import TABLES, ordered, pool


def main(args):
    rundirs = [a for a in args if "=" not in a]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    with open(os.path.join(rundirs[0], "model.toml"), "rb") as f:
        tests = opts["tests"].split(",") if "tests" in opts else tomllib.load(f)["selected"]
    if len(tests) != 1:
        raise ValueError(f"the fitted order needs a single test function, not {tests}")
    test = tests[0]
    stats, _ = pool(rundirs)
    present = {k[:2] for k in stats}
    hexps = sorted({k[2] for k in stats})

    # the least squares slope of log2 |bias| against log2 h = -hexp
    def order(m, P):
        ss = [stats.get((m, P, k, test)) for k in hexps]
        if any(s is None or s[3] > 0 for s in ss):
            return "n/a"
        xs = [-k for k in hexps]
        ys = [math.log2(abs(s[0])) for s in ss]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        return f"{sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs):.2f}"

    rows = [(title, ordered(configs)) for title, configs in TABLES if present.intersection(configs)]
    out = [f"Fitted order of the numerical bias for {test}: least squares slope of log2 |bias| against log2 h over "
           f"h = 2^-{hexps[0]:g}, ..., 2^-{hexps[-1]:g}, pooled over "
           f"{', '.join(os.path.basename(os.path.normpath(d)) for d in rundirs)}.", "",
           "| gradients per step | " + " | ".join(m for m, _ in rows[0][1]) + " |",
           "|---|" + "---|" * len(rows[0][1])]
    for title, configs in rows:
        cells = [f"{order(m, P)} (P = {P})" for m, P in configs]
        out.append(f"| {title.split(': ')[1].split()[0]} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    tdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
    os.makedirs(tdir, exist_ok=True)
    name = "+".join(os.path.basename(os.path.normpath(d)) for d in rundirs)
    path = os.path.join(tdir, f"{name}_tests-{test}_order.md")
    with open(path, "w") as f:
        f.write(text)
    print("written:", path)


if __name__ == "__main__":
    main(sys.argv[1:])
