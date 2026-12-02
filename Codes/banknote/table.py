"""Tables of the errors and running times of the runs at one number of gradient evaluations per step, from saved data
only.

    python table.py 384

For E evaluations per step, h = 2^-9 and T = 10^5, two tables: NC-SGLM with the columns RC-SGLM, SC-SGLM, IC-SGLM,
CC-SGLM (P = E/2) and SGLM (P = E), and NC-SGLD with the columns RC-SGLD, SC-SGLD, IC-SGLD, CC-SGLD and SGLD (P = E).
The rows are the maximal bias, the largest |bias| over the coordinates of the posterior means over all chains at the end
of the run, against the NUTS means of data/nuts_reference/moments.toml, in the units of the coordinates (the end point
of the curves of plot_bias.py); the variance error, the largest |Var / Var_NUTS - 1| over the coordinates; each with
twice its standard error at the coordinate of the largest value (spread of the chain values over sqrt(chains)); and
the running time of the run (all chains, one per thread) in minutes to one decimal, from the last line of
results/{tag}.log. The errors come from
the running sums of data/{tag}/moments.f64 of run.jl at the last checkpoint. Prints the tables and writes
tables/nc_sglm_E{E}.md and tables/nc_sgld_E{E}.md.
"""

import os
import re
import sys
import tomllib

import numpy as np

KH = 9
TSTR = "1e5"
TABLES = (("nc_sglm", "NC-SGLM", ["RC-SGLM", "SC-SGLM", "IC-SGLM", "CC-SGLM", "SGLM"]),
          ("nc_sgld", "NC-SGLD", ["RC-SGLD", "SC-SGLD", "IC-SGLD", "CC-SGLD", "SGLD"]))


def tag(scheme, E):
    P = E // 2 if scheme.endswith("-SGLM") else E
    return f"{scheme.lower().replace('-', '_')}_P{P}_h{KH}_T{TSTR}"


def errors(dir, tag, mapest, mn, vn):
    """largest |bias| and largest |relative variance error| over the coordinates, each with its standard error there"""
    with open(os.path.join(dir, "data", tag, "meta.toml"), "rb") as f:
        meta = tomllib.load(f)
    d, nck, nch = meta["d"], meta["checkpoints"], meta["chains"]
    m = d + d * (d + 1) // 2
    S = np.fromfile(os.path.join(dir, "data", tag, "moments.f64"), dtype=np.float64).reshape(nch, nck, m)[:, -1, :]
    steps = nck * meta["steps_per_checkpoint"]
    diag = [d + j * (j + 1) // 2 - 1 for j in range(1, d + 1)]   # positions of the products (j, j)

    def values(s, n):
        """signed bias of the means and variances of the coordinates from the running sums s over n steps"""
        mu = s[:d] / n
        return mapest + mu - mn, s[diag] / n - mu ** 2

    b, v = values(S.sum(axis=0), steps * nch)
    rel = v / vn - 1
    cb, cv = zip(*(values(S[c], steps) for c in range(nch)))
    # standard errors from the signed chain values, so that chains of opposite sign are not folded
    seb = np.std(np.array(cb), axis=0, ddof=1) / np.sqrt(nch)
    sev = np.std(np.array(cv) / vn - 1, axis=0, ddof=1) / np.sqrt(nch)
    kb, kv = np.argmax(np.abs(b)), np.argmax(np.abs(rel))
    return (abs(b[kb]), seb[kb]), (abs(rel[kv]), sev[kv])


def runtime(dir, tag):
    with open(os.path.join(dir, "results", f"{tag}.log")) as f:
        return float(re.search(r"steps in ([0-9.]+) s", f.read()).group(1))


def main(args):
    E = int(args[0])
    dir = os.path.dirname(os.path.abspath(__file__))
    mapest = np.loadtxt(os.path.join(dir, "results", "laplace.csv"), delimiter=",")[:, 0]
    with open(os.path.join(dir, "data", "nuts_reference", "moments.toml"), "rb") as f:
        mom = tomllib.load(f)
    mn, vn = np.array(mom["mean"]), np.diag(np.array(mom["cov"]))
    tdir = os.path.join(dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for name, title, schemes in TABLES:
        cols = [(errors(dir, tag(s, E), mapest, mn, vn), runtime(dir, tag(s, E))) for s in schemes]
        out = [f"{title}, {E} evaluations of the stochastic gradient per step, h = 2^-{KH}, T = {TSTR} per chain, "
               f"32 chains: maximal bias of the posterior means and largest relative variance error over the "
               f"coordinates against NUTS, with 2 standard errors, and running time of the run.", "",
               "| | " + " | ".join(schemes) + " |",
               "|---|" + "---|" * len(schemes),
               "| maximal bias | " + " | ".join(f"{b:.3g} ± {2 * s:.1g}" for ((b, s), _), _ in cols) + " |",
               "| variance error | " + " | ".join(f"{v:.3g} ± {2 * s:.1g}" for (_, (v, s)), _ in cols) + " |",
               "| running time (min) | " + " | ".join(f"{t / 60:.1f}" for _, t in cols) + " |"]
        text = "\n".join(out) + "\n"
        print(text)
        path = os.path.join(tdir, f"{name}_E{E}.md")
        with open(path, "w") as f:
            f.write(text)
        print("written:", path)


if __name__ == "__main__":
    main(sys.argv[1:])
