"""Tables of the root mean square error (RMSE) or of the numerical bias, four methods by the step sizes of the runs, from one or
more runs of simulate.jl, pooled.

The runs (different seeds, so independent chains) are pooled chain by chain from their averages.csv. With the option
quantity=rmse (the default), each cell is the RMSE: the square root of the mean over the chains of the sum, over the
selected test functions, of the squared error of the time average along one chain, with twice its standard error (delta
method); the runs must have the same time t_chain of a chain. With quantity=bias, every chain average is weighted by its
time t_chain from run.toml: the bias is the weighted mean minus the exact expectation, its standard error is
sqrt(s^2 / sum T) with s^2 = sum T (a - mean)^2 / (n - 1) over the n chains, and each cell is the largest absolute bias
over the selected test functions, with twice the standard error of that bias. The selected test functions are those of
the model.toml of the first run (cos_1, bump_well_1 and bump_well_3 for the models of make_model.jl); "diverged k/n"
marks a configuration in which k of the n chains diverged.
    P2_4, 4 stochastic gradients per step: SGLD, RC-SGLD and SGLM with P = 4; RC-SGLM with P = 2.
    P4_8, 8 stochastic gradients per step: SGLD, RC-SGLD and SGLM with P = 8; RC-SGLM with P = 4.
    P8_16, 16 stochastic gradients per step: SGLD, RC-SGLD and SGLM with P = 16; RC-SGLM with P = 8.
Each table is named by its batch sizes, as the run directories of run_T4e8.sh. A table none of whose configurations is
in the runs is skipped. With quantity=rmse, the ratio of the RMSE of P8_16 to that of P4_8, method by method and step
size by step size, shows the effect of a batch size twice as large. The
RMSE or the bias of every selected test function follows the tables. Prints the tables and writes them to tables/<run directory names joined by +>_<quantity>.md. The
option tests=f,g,... replaces the selected test functions of model.toml, and the file name then has _tests-f-g-...
before _<quantity>.

    python3 table.py results/run_T5.0e+07_multi10_xsin1.0_sig1.0_seed1_P4_8_16 [results/... ...] [tests=f,g,...] [quantity=bias]
"""

import csv
import math
import os
import sys
import tomllib
from collections import defaultdict

TABLES = [
    ("P2_4: 4 stochastic gradients per step",
     [("SGLD", 4), ("RC-SGLD", 4), ("SGLM", 4), ("RC-SGLM", 2)]),
    ("P4_8: 8 stochastic gradients per step",
     [("SGLD", 8), ("RC-SGLD", 8), ("SGLM", 8), ("RC-SGLM", 4)]),
    ("P8_16: 16 stochastic gradients per step",
     [("SGLD", 16), ("RC-SGLD", 16), ("SGLM", 16), ("RC-SGLM", 8)]),
]
# the RMSE of the second table divided by that of the first: the same methods with twice the batch size
RATIO = (2, 3)
# the order of the rows of every printed table
ROW_ORDER = ("RC-SGLM", "SGLM", "RC-SGLD", "SGLD")


def ordered(configs):
    return sorted(configs, key=lambda c: ROW_ORDER.index(c[0]))


# pooled statistics per (method, P, hexp, test): bias, standard error, chains used, chains diverged, total time
def pool(rundirs):
    chains = defaultdict(list)
    exact, evals = {}, {}
    for d in rundirs:
        with open(os.path.join(d, "run.toml"), "rb") as f:
            T = float(tomllib.load(f)["t_chain"])
        for r in csv.DictReader(open(os.path.join(d, "averages.csv"))):
            key = (r["method"], int(r["P"]), float(r["hexp"]), r["test"])
            chains[key].append((T, float(r["average"])))
            exact[r["test"]] = float(r["exact"])
            evals[(r["method"], int(r["P"]))] = r["evals"]
    stats = {}
    for key, cs in chains.items():
        ok = [(T, a) for T, a in cs if not math.isnan(a)]
        n, ndiv = len(ok), len(cs) - len(ok)
        W = sum(T for T, _ in ok)
        if n < 2:
            stats[key] = (math.nan, math.nan, n, ndiv, W)
            continue
        mean = sum(T * a for T, a in ok) / W
        s2 = sum(T * (a - mean) ** 2 for T, a in ok) / (n - 1)
        stats[key] = (mean - exact[key[3]], math.sqrt(s2 / W), n, ndiv, W)
    return stats, evals


# root mean square error per (method, P, hexp) over the given tests: the square root of the mean over the chains of
# sum_f (a_f - exact_f)^2, with a_f the time average of f along one chain, its standard error by the delta method
# (standard error of the mean over the chains divided by 2 RMSE), chains used and chains diverged; and the common time
# of a chain, since the MSE of a time average depends on it
def pool_rmse(rundirs, tests):
    errors = defaultdict(lambda: defaultdict(float))
    times = set()
    for d in rundirs:
        with open(os.path.join(d, "run.toml"), "rb") as f:
            times.add(float(tomllib.load(f)["t_chain"]))
        for r in csv.DictReader(open(os.path.join(d, "averages.csv"))):
            if r["test"] in tests:
                key = (r["method"], int(r["P"]), float(r["hexp"]))
                errors[key][(d, r["chain"])] += (float(r["average"]) - float(r["exact"])) ** 2
    if len(times) > 1:
        raise ValueError(f"runs with different times of a chain {sorted(times)}: their MSE cannot be pooled")
    stats = {}
    for key, es in errors.items():
        ok = [e for e in es.values() if not math.isnan(e)]
        n, ndiv = len(ok), len(es) - len(ok)
        if n < 2:
            stats[key] = (math.nan, math.nan, n, ndiv)
            continue
        mse = sum(ok) / n
        s2 = sum((e - mse) ** 2 for e in ok) / (n - 1)
        stats[key] = (math.sqrt(mse), math.sqrt(s2 / n) / (2 * math.sqrt(mse)), n, ndiv)
    return stats, times.pop()


def main(args):
    rundirs = [a for a in args if "=" not in a]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    quantity = opts.get("quantity", "rmse")
    if quantity not in ("rmse", "bias"):
        raise ValueError(f"unknown quantity {quantity}: use rmse or bias")
    stats, evals = pool(rundirs)
    with open(os.path.join(rundirs[0], "model.toml"), "rb") as f:
        tests = opts["tests"].split(",") if "tests" in opts else tomllib.load(f)["selected"]
    present = {k[:2] for k in stats}
    hexps = sorted({k[2] for k in stats})
    header = "| method | gradients per step | " + " | ".join(f"h = 2^-{k:g}" for k in hexps) + " |"
    rule = "|---|---|" + "---|" * len(hexps)

    def cell(m, P, k, ts, signed):
        ss = [stats.get((m, P, k, t)) for t in ts]
        if any(s is None for s in ss):
            return "not run"
        if any(s[3] > 0 for s in ss):
            return f"diverged {ss[0][3]}/{ss[0][2] + ss[0][3]}"
        s = max(ss, key=lambda s: abs(s[0]))
        return (f"{s[0]:+.2e}" if signed else f"{abs(s[0]):.2e}") + f" ± {2 * s[1]:.0e}"

    def rcell(rs, m, P, k):
        s = rs.get((m, P, k))
        if s is None:
            return "not run"
        if s[3] > 0:
            return f"diverged {s[3]}/{s[2] + s[3]}"
        return f"{s[0]:.2e} ± {2 * s[1]:.0e}"

    some = next(iter(stats.values()))
    out = [f"Pooled over {', '.join(os.path.basename(os.path.normpath(d)) for d in rundirs)}: "
           f"{some[2] + some[3]} chains, total time {some[4]:.2e} per configuration.", ""]
    if quantity == "rmse":
        rs, T = pool_rmse(rundirs, tests)
        caption = (f"RMSE: square root of the sum over {', '.join(tests)} of the mean square error of the time average "
                   f"along one chain over the time {T:.1e}, with 2 standard errors.")
    else:
        caption = "Largest |bias| over " + ", ".join(tests) + ", with 2 standard errors."
    for title, configs in TABLES:
        if not present.intersection(configs):
            continue
        out += [f"### {title}", "", caption, "", header, rule]
        for m, P in ordered(configs):
            cells = [rcell(rs, m, P, k) if quantity == "rmse" else cell(m, P, k, tests, False) for k in hexps]
            out.append(f"| {m} (P = {P}) | {evals.get((m, P), '?')} | " + " | ".join(cells) + " |")
        out.append("")
    (t1, c1), (t3, c3) = TABLES[RATIO[0] - 1], TABLES[RATIO[1] - 1]
    if quantity == "rmse" and present.issuperset(c1 + c3):
        out += [f"### RMSE ratio {t3.split(':')[0]} / {t1.split(':')[0]}: the batch size twice as large", "",
                "| method | " + " | ".join(f"h = 2^-{k:g}" for k in hexps) + " |", "|---|" + "---|" * len(hexps)]
        for (m, P1), (m3, P3) in zip(ordered(c1), ordered(c3)):
            assert m == m3 and P3 == 2 * P1, (m, P1, m3, P3)
            cells = []
            for k in hexps:
                a, b = rs.get((m, P1, k)), rs.get((m, P3, k))
                ok = a is not None and b is not None and a[3] == 0 and b[3] == 0
                cells.append(f"{100 * b[0] / a[0]:.0f}%" if ok else "n/a")
            out.append(f"| {m} (P = {P1} to {P3}) | " + " | ".join(cells) + " |")
        out.append("")
    per_test = {t: pool_rmse(rundirs, [t])[0] for t in tests} if quantity == "rmse" else None
    out += [f"### {'RMSE' if quantity == 'rmse' else 'Bias'} of every selected test function, with 2 standard errors",
            "", "| method | test | " + " | ".join(f"h = 2^-{k:g}" for k in hexps) + " |",
            "|---|---|" + "---|" * len(hexps)]
    for m, P in dict.fromkeys(c for _, cs in TABLES for c in ordered(cs) if c in present):
        for t in tests:
            cells = [rcell(per_test[t], m, P, k) if quantity == "rmse" else cell(m, P, k, [t], True) for k in hexps]
            out.append(f"| {m} (P = {P}) | {t} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    tdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
    os.makedirs(tdir, exist_ok=True)
    name = "+".join(os.path.basename(os.path.normpath(d)) for d in rundirs)
    path = os.path.join(tdir, name + ("_tests-" + "-".join(tests) if "tests" in opts else "") + f"_{quantity}.md")
    with open(path, "w") as f:
        f.write(text)
    print("written:", path)


if __name__ == "__main__":
    main(sys.argv[1:])
