# Errors of several runs of run.jl against the NUTS reference at the end of the runs.
#
#   julia --project=. compare.jl tag1 tag2 ...   > results/compare_{name}.log
#
# For each run tag, data/{tag}/moments.f64 holds the running sums of each chain (run.jl); the reference is
# data/nuts_reference/moments.toml. Per coordinate: the bias of the mean in units of the NUTS standard deviation and the
# relative error Var / Var_NUTS - 1 of the variance; per pair i < j: the error of the correlation. The standard error of
# each is the spread of the chain values over sqrt(chains). Prints the largest |error| of each kind with its coordinate
# and standard error, one line per run, then the errors of every coordinate.

include("model.jl")
using .Banknote
using LinearAlgebra, Statistics, Printf, TOML, DelimitedFiles

const DIR = @__DIR__
const MAP = readdlm(joinpath(DIR, "results", "laplace.csv"), ',')[:, 1]
mom = TOML.parsefile(joinpath(DIR, "data", "nuts_reference", "moments.toml"))
const MN = Float64.(mom["mean"])
const CN = reduce(hcat, [Float64.(c) for c in mom["cov"]])
const DIM = length(MN)
const SDN = sqrt.(diag(CN))
corr(C) = C ./ sqrt.(diag(C) * diag(C)')
const RN = corr(CN)
const PAIRS = [(i, j) for j in 1:DIM for i in 1:j - 1]

"mean bias / NUTS sd, relative variance errors, correlation errors from the running sums s over m steps"
function errors(s, m)
    mu = s[1:DIM] ./ m
    C = zeros(DIM, DIM)
    q = DIM
    for j in 1:DIM, i in 1:j
        q += 1
        C[i, j] = C[j, i] = s[q] / m - mu[i] * mu[j]
    end
    R = corr(C)
    return ((MAP .+ mu .- MN) ./ SDN, diag(C) ./ diag(CN) .- 1, [R[i, j] - RN[i, j] for (i, j) in PAIRS])
end

function run_errors(tag)
    meta = TOML.parsefile(joinpath(DIR, "data", tag, "meta.toml"))
    nck, nch = meta["checkpoints"], meta["chains"]
    m = nck * meta["steps_per_checkpoint"]
    NM = DIM + DIM * (DIM + 1) ÷ 2
    CK = reshape(read!(joinpath(DIR, "data", tag, "moments.f64"), zeros(NM * nck * nch)), NM, nck, nch)
    pooled = errors(vec(sum(CK[:, nck, :]; dims=2)), m * nch)
    ch = [errors(CK[:, nck, c], m) for c in 1:nch]
    se = [vec(std(reduce(hcat, [e[q] for e in ch]); dims=2)) ./ sqrt(nch) for q in 1:3]
    return meta, pooled, se
end

res = [(tag, run_errors(tag)...) for tag in ARGS]
names = ["mean bias / sd", "relative variance error", "correlation error"]
for (tag, meta, e, se) in res
    @printf("%-22s %-8s P = %4d, h = %.3e, T = %.3e, %d chains, %d evaluations per step\n", tag, meta["scheme"], meta["P"],
            meta["h"], meta["T"], meta["chains"], meta["evaluations_per_step"])
    for q in 1:3
        k = argmax(abs.(e[q]))
        where = q == 3 ? "$(FEATURES[PAIRS[k][1]]), $(FEATURES[PAIRS[k][2]])" : FEATURES[k]
        @printf("    %-24s max |error| %.3e (%s), se there %.1e, largest se %.1e\n", names[q], abs(e[q][k]), where, se[q][k],
                maximum(se[q]))
    end
end
println("per coordinate: mean bias / NUTS sd and relative variance error")
for (tag, _, e, se) in res
    println("  ", tag)
    for k in 1:DIM
        @printf("    %-12s %+.3e +- %.1e    %+.3e +- %.1e\n", FEATURES[k], e[1][k], se[1][k], e[2][k], se[2][k])
    end
end
