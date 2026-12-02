# NUTS (Hoffman and Gelman 2014, AdvancedHMC.jl) on the banknote logistic regression posterior (model.jl), for the
# reference moments of pi.
#
#   julia --project=. -t 32 nuts_reference.jl N [nchain=32] [--dry]   > results/nuts_reference.log
#
# Stan's defaults: multinomial NUTS with maximum tree depth 10, diagonal mass matrix and step size adapted over 1000
# warm-up draws (windowed adaptation, target acceptance 0.8). Each chain starts from the MAP (results/laplace.csv of
# setup.jl) and keeps the N draws after the warm-up. The run prints the time, the cost in gradient evaluations and the
# stability diagnostics: divergent transitions, step sizes, tree depths, acceptance, ESS and R-hat. With --dry nothing
# is written; without it, the draws are stored, before the diagnostics, in data/nuts_reference/samples.f64 (Float64,
# d x N x nchain) with meta.toml, and the mean and covariance of all draws in data/nuts_reference/moments.toml.
# Progress lines every 30 s.

include("model.jl")
using .Banknote
using AdvancedHMC, AbstractMCMC, LogDensityProblems, MCMCDiagnosticTools
using LinearAlgebra, Random, Statistics, Printf, TOML, DelimitedFiles, Base.Threads

const ARGV = [a for a in ARGS if !startswith(a, "--")]
const DRY = "--dry" in ARGS
const NDRAW = parse(Int, ARGV[1])
const NCHAIN = length(ARGV) >= 2 ? parse(Int, ARGV[2]) : 32
const NWARM = 1000
const DELTA = 0.8
const MAXDEPTH = 10
const REPORT = 30.0
const OUT = joinpath(@__DIR__, "data", "nuts_reference")

BLAS.set_num_threads(1)
logline(s) = (println(s); flush(stdout))
const D = load_data(joinpath(@__DIR__, "data", "data_banknote_authentication.txt"))
const N = size(D.X, 1)
const DIM = size(D.X, 2)
const MAP = readdlm(joinpath(@__DIR__, "results", "laplace.csv"), ',')[:, 1]
const LAP_SD = readdlm(joinpath(@__DIR__, "results", "laplace.csv"), ',')[:, 2]
if !DRY
    isdir(OUT) && error("$OUT exists; results are never overwritten")
    mkpath(OUT)
end
logline(@sprintf("NUTS, full gradient: n = %d, d = %d, %d warm-up + %d draws per chain, %d chains, target acceptance %.2f, max tree depth %d, diagonal metric, threads = %d, BLAS threads = %d%s",
                 N, DIM, NWARM, NDRAW, NCHAIN, DELTA, MAXDEPTH, nthreads(), BLAS.get_num_threads(), DRY ? ", dry run (nothing saved)" : ""))

# log pi = -U and its gradient, with the work vector of one chain; the gradient is a new vector (AdvancedHMC keeps it)
struct Posterior
    r::Vector{Float64}
end
Posterior() = Posterior(zeros(N))
LogDensityProblems.dimension(::Posterior) = DIM
LogDensityProblems.capabilities(::Type{Posterior}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(p::Posterior, θ) = -potential_grad!(zeros(DIM), p.r, D, θ)
function LogDensityProblems.logdensity_and_gradient(p::Posterior, θ)
    g = zeros(DIM)
    U = potential_grad!(g, p.r, D, θ)
    return -U, rmul!(g, -1)
end

# chain c: its draws after the warm-up go to S[:, :, c] as they are produced; the per-draw statistics are summed,
# index 1 over the warm-up and index 2 over the draws
function chain!(S, c, seed, report)
    rng = Xoshiro(seed)
    it = AbstractMCMC.steps(rng, AbstractMCMC.LogDensityModel(Posterior()), NUTS(DELTA; max_depth=MAXDEPTH);
                            n_adapts=NWARM, initial_params=copy(MAP))
    ngrad, ndiv = [0, 0], [0, 0]
    dsum, dmin, dmax, dhit, acc, ϵ = 0, typemax(Int), 0, 0, 0.0, 0.0
    t0 = last = time()
    twarm = 0.0
    for (i, tr) in enumerate(Iterators.take(it, NWARM + NDRAW))
        s = tr.stat
        w = i <= NWARM ? 1 : 2
        ngrad[w] += s.n_steps
        ndiv[w] += s.numerical_error
        if i == NWARM
            twarm = time() - t0
        elseif i > NWARM
            k = i - NWARM
            k == 1 && (ϵ = s.step_size)
            dsum += s.tree_depth
            dmin, dmax = min(dmin, s.tree_depth), max(dmax, s.tree_depth)
            dhit += s.tree_depth == MAXDEPTH
            acc += s.acceptance_rate
            S[:, k, c] .= tr.z.θ
        end
        if report && time() - last > REPORT
            last = time()
            logline(@sprintf("    chain 1 at draw %d of %d after %.0f s, step size %.4f, tree depth %d",
                             i, NWARM + NDRAW, last - t0, s.step_size, s.tree_depth))
        end
    end
    return (ngrad=ngrad, ndiv=ndiv, dsum=dsum, dmin=dmin, dmax=dmax, dhit=dhit, acc=acc / NDRAW, ϵ=ϵ, twarm=twarm,
            t=time() - t0)
end

S = zeros(DIM, NDRAW, NCHAIN)
res = Vector{Any}(undef, NCHAIN)
t0 = time()
@threads for c in 1:NCHAIN
    res[c] = chain!(S, c, 93_500_000 + c, c == 1)
end
total = time() - t0
X = reshape(S, DIM, :)
mX, cX = vec(mean(X; dims=2)), cov(X; dims=2)
if DRY
    logline("dry run: nothing written")
else
    write(joinpath(OUT, "samples.f64"), S)
    open(joinpath(OUT, "meta.toml"), "w") do io
        TOML.print(io, Dict("sampler" => "NUTS (AdvancedHMC)", "warmup" => NWARM, "n_per_chain" => NDRAW, "chains" => NCHAIN,
                            "target_acceptance" => DELTA, "max_depth" => MAXDEPTH, "metric" => "diagonal",
                            "dtype" => "Float64", "layout" => "d x n_per_chain x chains, column-major",
                            "n" => N, "d" => DIM, "sigma0sq" => D.sigma0sq, "features" => FEATURES,
                            "start" => "MAP of results/laplace.csv"))
    end
    open(joinpath(OUT, "moments.toml"), "w") do io
        TOML.print(io, Dict("mean" => mX, "cov" => [cX[:, j] for j in 1:DIM], "draws" => NDRAW * NCHAIN))
    end
    logline(@sprintf("wrote %s (%.2f GB)", OUT, filesize(joinpath(OUT, "samples.f64")) / 1e9))
end

ngw, ngd = sum(r.ngrad[1] for r in res), sum(r.ngrad[2] for r in res)
tt, tw = [r.t for r in res], [r.twarm for r in res]
logline(@sprintf("%d chains in %.1f s; per chain %.1f to %.1f s (warm-up %.1f to %.1f s)",
                 NCHAIN, total, minimum(tt), maximum(tt), minimum(tw), maximum(tw)))
logline(@sprintf("gradient evaluations: %.3e in total, %.1f per draw after warm-up (%.1f during warm-up), %.2f microseconds each per chain",
                 ngw + ngd, ngd / (NDRAW * NCHAIN), ngw / (NWARM * NCHAIN), 1e6 * sum(tt) / (ngw + ngd)))
ss = [r.ϵ for r in res]
logline(@sprintf("step size after adaptation: %.4f to %.4f", minimum(ss), maximum(ss)))
logline(@sprintf("tree depth after warm-up: mean %.2f, range %d to %d, %d draws at the maximum %d",
                 sum(r.dsum for r in res) / (NDRAW * NCHAIN), minimum(r.dmin for r in res), maximum(r.dmax for r in res),
                 sum(r.dhit for r in res), MAXDEPTH))
logline(@sprintf("divergent transitions: %d of %d draws after warm-up, %d of %d during warm-up",
                 sum(r.ndiv[2] for r in res), NDRAW * NCHAIN, sum(r.ndiv[1] for r in res), NWARM * NCHAIN))
acc = [r.acc for r in res]
logline(@sprintf("mean acceptance after warm-up: %.3f to %.3f over the chains (target %.2f)", minimum(acc), maximum(acc), DELTA))
logline(@sprintf("max |mean - MAP| / Laplace sd = %.4f, max |sd / Laplace sd - 1| = %.4f",
                 maximum(abs.(mX .- MAP) ./ LAP_SD), maximum(abs.(sqrt.(diag(cX)) ./ LAP_SD .- 1))))
eb, et, rh = zeros(DIM), zeros(DIM), zeros(DIM)
for m in 1:DIM
    x = S[m, :, :]
    eb[m], et[m], rh[m] = ess(x; kind=:bulk), ess(x; kind=:tail), rhat(x)
    logline(@sprintf("    %-20s mean %+.5e, sd %.5e, ESS bulk %.0f, tail %.0f, R-hat %.5f", FEATURES[m], mX[m],
                     sqrt(cX[m, m]), eb[m], et[m], rh[m]))
end
logline(@sprintf("ESS of the %d draws: bulk %.0f to %.0f, tail %.0f to %.0f over the %d coordinates; R-hat %.5f to %.5f",
                 NDRAW * NCHAIN, minimum(eb), maximum(eb), minimum(et), maximum(et), DIM, minimum(rh), maximum(rh)))
