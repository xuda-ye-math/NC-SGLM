"""Table of the capping probability of RC-SGLM and of the gain in accuracy by the noise correction, two rows for every
table of table.py (4, 8 and 16 stochastic gradients per step) by the step sizes of the runs, from saved data only.

    python3 table_capping.py results/capping_multi10_xsin1.0_sig1.0_seed1.csv results/run_T4.0e+08_..._P2_4 [results/... ...] [tests=f]

The first argument is the output of capping.jl, the others are the run directories, pooled as in table.py; a table none
of whose configurations is in the runs is skipped. For every table, the first row is the probability that the noise
factor of RC-SGLM, at its batch size in the table, is capped in a step under exact samples of pi (capping.jl), and the
second row is the bias of SGLM divided by the bias of RC-SGLM at the same number of stochastic gradients per step, with
twice its standard error (delta method, from the standard errors of the two biases of table.py with quantity=bias). The
bias is that of the single test function of the option tests=f, or of the single selected test function of the
model.toml of the first run. Prints the table and writes it to tables/<run directory names joined by +>_tests-<f>_capping.md.
"""

import csv
import math
import os
import sys
import tomllib

from table import TABLES, pool


def main(args):
    capfile, rundirs = args[0], [a for a in args[1:] if "=" not in a]
    opts = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    with open(os.path.join(rundirs[0], "model.toml"), "rb") as f:
        tests = opts["tests"].split(",") if "tests" in opts else tomllib.load(f)["selected"]
    if len(tests) != 1:
        raise ValueError(f"the ratio of the biases needs a single test function, not {tests}")
    test = tests[0]
    cap = {(int(r["P"]), float(r["hexp"])): (float(r["probability"]), int(r["n"])) for r in csv.DictReader(open(capfile))}
    stats, _ = pool(rundirs)
    present = {k[:2] for k in stats}
    hexps = sorted({k[2] for k in stats})

    def ratio(sglm, rc, k):
        a, b = stats.get((*sglm, k, test)), stats.get((*rc, k, test))
        if a is None or b is None:
            return "not run"
        if a[3] > 0 or b[3] > 0:
            return "diverged"
        r = a[0] / b[0]
        return f"{r:.3g} ± {2 * abs(r) * math.hypot(a[1] / a[0], b[1] / b[0]):.1g}"

    ns = {n for _, n in cap.values()}
    out = [f"Capping probability of RC-SGLM under {', '.join(f'{n:.0e}' for n in sorted(ns))} exact samples of pi "
           f"({os.path.basename(capfile)}), and bias of SGLM / bias of RC-SGLM for {test} with 2 standard errors, "
           f"pooled over {', '.join(os.path.basename(os.path.normpath(d)) for d in rundirs)}.", "",
           "| gradients per step | row | " + " | ".join(f"h = 2^-{k:g}" for k in hexps) + " |",
           "|---|---|" + "---|" * len(hexps)]
    for title, configs in TABLES:
        if not present.intersection(configs):
            continue
        evals = title.split(": ")[1].split()[0]
        sglm = next(c for c in configs if c[0] == "SGLM")
        rc = next(c for c in configs if c[0] == "RC-SGLM")
        cells = [f"{cap[(rc[1], k)][0]:.1e}" if (rc[1], k) in cap else "not computed" for k in hexps]
        out.append(f"| {evals} | capping probability, RC-SGLM (P = {rc[1]}) | " + " | ".join(cells) + " |")
        cells = [ratio(sglm, rc, k) for k in hexps]
        out.append(f"| {evals} | SGLM (P = {sglm[1]}) / RC-SGLM (P = {rc[1]}) | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    tdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
    os.makedirs(tdir, exist_ok=True)
    name = "+".join(os.path.basename(os.path.normpath(d)) for d in rundirs)
    path = os.path.join(tdir, f"{name}_tests-{test}_capping.md")
    with open(path, "w") as f:
        f.write(text)
    print("written:", path)


if __name__ == "__main__":
    main(sys.argv[1:])
