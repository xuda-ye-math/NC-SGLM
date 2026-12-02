# Twelve schemes on the banknote logistic regression posterior (model.jl), with the errors of the posterior means and
# variances monitored during the run.
#
#   julia --project=. -t 32 run.jl SCHEME P h T [nchain=32] [--dry]   > results/{tag}.log,   h = 2^{-k}
#
# SCHEME, the update, the state averaged at every step after the burn-in, and the run tag (P is 0 for the
# full-gradient schemes; T in the tag is written m e{e}, as 2e4 or 1e5):
#   EM       Y_{k+1} = Y_k - h grad U(Y_k) + sqrt(2h) chi_k                                      Y_k   em_h{k}_T{T}
#   LM       Z_k = Y_k + sqrt(h/2) chi_k,  Y_{k+1} = Y_k - h grad U(Z_k) + sqrt(2h) chi_k           Z_k   lm_h{k}_T{T}
#   SGLD     Y_{k+1} = Y_k - h g_P(Y_k; xi_k) + sqrt(2h) chi_k                                    Y_k   sgld_P{P}_h{k}_T{T}
#   SGLM     Z_k as in LM,  Y_{k+1} = Y_k - h g_P(Z_k; xi_k) + sqrt(2h) chi_k                     Z_k   sglm_P{P}_h{k}_T{T}
#   XC-SGLD  Y_{k+1} = Y_k - h g_P(Y_k; xi_k) + sqrt(2h) S_P(Y_k; xi_k) chi_k                      Y_k   xc_sgld_P{P}_h{k}_T{T}
#   XC-SGLM  Z_k as in LM,  Y_{k+1} = Y_k - h g_P(Z_k; xi_k) + sqrt(2h) S_P(Y_k; xi_k) chi_k        Z_k   xc_sglm_P{P}_h{k}_T{T}
# with XC one of the four noise correctors and S_P its factor, computed exactly from Chat_P(Y_k; xi_k) by
# ../noise_factor.jl:
#   CC   I_d - (h/4) Chat_P                  linear_factor!
#   RC   (I_d - (h/2) Chat_P)_+^{1/2}        noise_factor_loops!     (eigendecomposition of Chat_P by Jacobi rotations)
#   SC   (I_d - (h/4) Chat_P)_+              stable_factor_loops!    (eigendecomposition of Chat_P by Jacobi rotations)
#   IC   (I_d + (h/4) Chat_P)^{-1}           inverse_factor_loops!   (eigendecomposition of Chat_P by Jacobi rotations)
# g_P is the stochastic gradient of model.jl with a batch xi_k of P indices drawn uniformly with replacement; XC-SGLM uses
# the same batch at Y_k and Z_k. LM in this Markov form is the Leimkuhler-Matthews scheme
# Z_{k+1} = Z_k - h grad U(Z_k) + sqrt(h/2)(chi_k + chi_{k+1}). Gradient evaluations per step: n for EM and LM, P for
# SGLD, SGLM and XC-SGLD, 2P for XC-SGLM.
#
# Each chain starts from Y_0 = MAP (results/laplace.csv of setup.jl), runs a burn-in of 10 time units, then the time T,
# and adds the state x minus the MAP and the products of its coordinates to running sums at every step. At 500
# checkpoints, the means and covariances over all chains are compared with the NUTS moments of
# data/nuts_reference/moments.toml: a line gives the largest |bias| of the means over the coordinates in units of the
# NUTS standard deviations, the largest relative variance error Var / Var_NUTS - 1, and the largest standard errors of
# both (spread of the chain values over sqrt(chains)). Writes data/{tag}/moments.f64 (the running sums, Float64,
# m x 500 x chains, m = d + d(d+1)/2: the d sums of x - MAP, then the sums of the products in the order (1,1), (1,2),
# (2,2), (1,3), ...) with meta.toml, and results/{tag}_trace.csv, one row per checkpoint. With --dry nothing is
# written. Progress lines every 30 s.

include("model.jl")
include(joinpath(@__DIR__, "..", "noise_factor.jl"))
using .Banknote
using LinearAlgebra, Random, Statistics, Printf, TOML, DelimitedFiles, Base.Threads

const ARGV = [a for a in ARGS if !startswith(a, "--")]
const DRY = "--dry" in ARGS
const SCHEME = ARGV[1]
const P = parse(Int, ARGV[2])
const H = parse(Float64, ARGV[3])
const T = parse(Float64, ARGV[4])
const NCHAIN = length(ARGV) >= 5 ? parse(Int, ARGV[5]) : 32
const TBURN = 10.0
const NCK = 500
const REPORT = 30.0
const PREFIX = Dict("EM" => 88, "LM" => 89, "SGLM" => 91, "RC-SGLM" => 94, "CC-SGLM" => 95, "IC-SGLM" => 96,
                    "SC-SGLM" => 97, "SGLD" => 98, "CC-SGLD" => 99, "RC-SGLD" => 84, "IC-SGLD" => 86, "SC-SGLD" => 87)
haskey(PREFIX, SCHEME) || error("unknown scheme $SCHEME")
const FULL = SCHEME in ("EM", "LM")
FULL && P != 0 && error("P must be 0 for the full-gradient scheme $SCHEME")
!FULL && P < 2 && error("P must be at least 2 for $SCHEME")
const ATZ = SCHEME == "LM" || endswith(SCHEME, "SGLM")
# the noise corrector: 0 for none, 1 CC, 2 RC, 3 SC, 4 IC
const KIND = occursin('-', SCHEME) ? findfirst(==(split(SCHEME, '-')[1]), ["CC", "RC", "SC", "IC"]) : 0
const NC = KIND > 0
isinteger(log2(H)) || error("h = $H is not a power of 2")
const KH = round(Int, -log2(H))
const TE = floor(Int, log10(T))
isinteger(T / 10.0^TE) || error("T = $T is not an integer times a power of 10")
const TSTR = "$(round(Int, T / 10.0^TE))e$(TE)"
const TAG = (FULL ? "$(lowercase(SCHEME))_h$(KH)" : "$(replace(lowercase(SCHEME), "-" => "_"))_P$(P)_h$(KH)") * "_T$(TSTR)"
const OUT = joinpath(@__DIR__, "data", TAG)
const TRACE = joinpath(@__DIR__, "results", "$(TAG)_trace.csv")
const REF = joinpath(@__DIR__, "data", "nuts_reference")

BLAS.set_num_threads(1)
logline(s) = (println(s); flush(stdout))
const D = load_data(joinpath(@__DIR__, "data", "data_banknote_authentication.txt"))
const N = size(D.X, 1)
const DIM = size(D.X, 2)
const NM = DIM + DIM * (DIM + 1) ÷ 2
const MAP = readdlm(joinpath(@__DIR__, "results", "laplace.csv"), ',')[:, 1]
!DRY && (isdir(OUT) || isfile(TRACE)) && error("$OUT or $TRACE exists; results are never overwritten")
const NSTEP = round(Int, T / H)
const NBURN = round(Int, TBURN / H)
const NMON = NSTEP ÷ NCK
(NSTEP * H == T && NBURN * H == TBURN && NMON * NCK == NSTEP) || error("T = $T, h = $H do not fit TBURN = $TBURN and $NCK checkpoints")
const EVALS = FULL ? N : (NC && ATZ ? 2P : P)
logline(@sprintf("%s: n = %d, d = %d, P = %d, h = %.3e, T = %.3e per chain, %d chains, %d gradient evaluations per step, %d checkpoints every %g time units, threads = %d%s",
                 SCHEME, N, DIM, P, H, T, NCHAIN, EVALS, NCK, NMON * H, nthreads(), DRY ? ", dry run (nothing saved)" : ""))

const REFOK = isfile(joinpath(REF, "moments.toml"))
!DRY && !REFOK && error("$(joinpath(REF, "moments.toml")) does not exist")
const MNUTS, CNUTS = if REFOK
    mom = TOML.parsefile(joinpath(REF, "moments.toml"))
    Float64.(mom["mean"]), reduce(hcat, [Float64.(c) for c in mom["cov"]])
else
    zeros(DIM), Matrix(1.0I, DIM, DIM)
end
const SDN = sqrt.(diag(CNUTS))

# running sums per checkpoint and chain; DONE[c] = last checkpoint of chain c
const CK = zeros(NM, NCK, NCHAIN)
const DONE = [Atomic{Int}(0) for _ in 1:NCHAIN]
const ERR = zeros(NCK, 2DIM)    # per coordinate: mean bias / NUTS sd, relative variance error
const STAT = zeros(NCK, 4)      # max |mean bias| / sd, max |relative variance error|, their largest standard errors
const PRINTED = Ref(0)
const LK = ReentrantLock()

"mean bias / NUTS sd and relative variance errors of the coordinates from running sums s over m steps"
function errors(s, m)
    mu = s[1:DIM] ./ m
    v = zeros(DIM)
    q = DIM
    for j in 1:DIM, i in 1:j
        q += 1
        i == j && (v[i] = s[q] / m - mu[i]^2)
    end
    return (MAP .+ mu .- MNUTS) ./ SDN, v ./ diag(CNUTS) .- 1
end

function report!(upto)
    lock(LK) do
        for jc in PRINTED[] + 1:upto
            m = jc * NMON
            pooled = errors(vec(sum(CK[:, jc, :]; dims=2)), m * NCHAIN)
            ch = [errors(CK[:, jc, c], m) for c in 1:NCHAIN]
            se = [vec(std(reduce(hcat, [e[q] for e in ch]); dims=2)) ./ sqrt(NCHAIN) for q in 1:2]
            kb, kv = argmax(abs.(pooled[1])), argmax(abs.(pooled[2]))
            ERR[jc, :] .= vcat(pooled[1], pooled[2])
            STAT[jc, :] .= (abs(pooled[1][kb]), abs(pooled[2][kv]), maximum(se[1]), maximum(se[2]))
            (jc % 10 == 0 || jc == NCK) && logline(@sprintf("    T = %10.1f: max |mean bias| / sd = %.3e (%s), max |relative variance error| = %.3e (%s), max se %.1e, %.1e",
                                                           m * H, STAT[jc, 1], FEATURES[kb], STAT[jc, 2], FEATURES[kv],
                                                           STAT[jc, 3], STAT[jc, 4]))
        end
        PRINTED[] = max(PRINTED[], upto)
    end
end

"g = n/P sum over the batch idx of grad ell_i(x) + prior gradient, with a work vector gi"
function batch_grad!(g, gi, x, idx)
    w = N / length(idx)
    @inbounds for m in 1:DIM
        g[m] = x[m] / D.sigma0sq
    end
    for i in idx
        datum_grad!(gi, D, x, i)
        @inbounds for m in 1:DIM
            g[m] += w * gi[m]
        end
    end
    return g
end

function chain!(c, seed, report, t0)
    rng = Xoshiro(seed)
    y, z, g, gi, χ, sχ, mu, r = copy(MAP), zeros(DIM), zeros(DIM), zeros(DIM), zeros(DIM), zeros(DIM), zeros(DIM), zeros(N)
    s = zeros(NM)
    G, idx = zeros(DIM, max(P, 1)), zeros(Int, max(P, 1))
    ws = LoopWorkspace(DIM)
    a, b = sqrt(H / 2), sqrt(2H)
    last = t0
    ntot = NBURN + NSTEP
    for k in 0:ntot - 1
        randn!(rng, χ)
        @inbounds for m in 1:DIM
            z[m] = ATZ ? y[m] + a * χ[m] : y[m]
        end
        j = k - NBURN
        if j >= 0
            q = DIM
            @inbounds for jj in 1:DIM
                xj = z[jj] - MAP[jj]
                s[jj] += xj
                for i in 1:jj
                    q += 1
                    s[q] += (z[i] - MAP[i]) * xj
                end
            end
            if (j + 1) % NMON == 0
                jc = (j + 1) ÷ NMON
                CK[:, jc, c] .= s
                DONE[c][] = jc
                report && report!(minimum(dd[] for dd in DONE))
            end
        end
        if FULL
            potential_grad!(g, r, D, z)
            @inbounds for m in 1:DIM
                y[m] += -H * g[m] + b * χ[m]
            end
        else
            rand!(rng, idx, 1:N)
            if NC
                for p in 1:P
                    datum_grad!(gi, D, y, idx[p])
                    @inbounds for m in 1:DIM
                        G[m, p] = N * gi[m]
                    end
                end
                if KIND == 1
                    linear_factor!(sχ, mu, G, χ, H)
                elseif KIND == 2
                    noise_factor_loops!(sχ, ws, G, χ, H)
                elseif KIND == 3
                    stable_factor_loops!(sχ, ws, G, χ, H)
                else
                    inverse_factor_loops!(sχ, ws, G, χ, H)
                end
            else
                sχ .= χ
            end
            if NC && !ATZ
                # XC-SGLD: the batch gradients at Y_k = Z_k are the columns of G; mu is their mean, summed in the order
                # of linear_factor!
                @inbounds for m in 1:DIM
                    mu[m] = 0.0
                end
                @inbounds for p in 1:P, m in 1:DIM
                    mu[m] += G[m, p]
                end
                @inbounds for m in 1:DIM
                    g[m] = mu[m] / P + y[m] / D.sigma0sq
                end
            else
                batch_grad!(g, gi, z, idx)
            end
            @inbounds for m in 1:DIM
                y[m] += -H * g[m] + b * sχ[m]
            end
        end
        isfinite(y[1]) || error("chain $c diverged at step $k")
        if report && k % 100_000 == 0 && time() - last > REPORT
            last = time()
            logline(@sprintf("    chain 1 at %.1f%% after %.0f s", 100k / ntot, last - t0))
        end
    end
end

t0 = time()
@threads for c in 1:NCHAIN
    chain!(c, PREFIX[SCHEME] * 1_000_000 + 500_000 + 1000P + c, c == 1, t0)
end
report!(NCK)
final = [errors(CK[:, NCK, c], NSTEP) for c in 1:NCHAIN]
se = [vec(std(reduce(hcat, [e[q] for e in final]); dims=2)) ./ sqrt(NCHAIN) for q in 1:2]
logline("per coordinate at T: mean bias / NUTS sd, relative variance error, each with its standard error")
for m in 1:DIM
    logline(@sprintf("    %-12s %+.3e +- %.1e    %+.3e +- %.1e", FEATURES[m], ERR[NCK, m], se[1][m], ERR[NCK, DIM + m], se[2][m]))
end
if DRY
    logline(@sprintf("%.3e steps in %.1f s; dry run: nothing written", (NBURN + NSTEP) * NCHAIN, time() - t0))
else
    mkpath(OUT)
    write(joinpath(OUT, "moments.f64"), CK)
    open(joinpath(OUT, "meta.toml"), "w") do io
        TOML.print(io, Dict("scheme" => SCHEME, "P" => P, "h" => H, "T" => T, "chains" => NCHAIN, "checkpoints" => NCK,
                            "steps_per_checkpoint" => NMON, "burn_in" => TBURN, "evaluations_per_step" => EVALS, "n" => N,
                            "d" => DIM, "sigma0sq" => D.sigma0sq, "dtype" => "Float64",
                            "layout" => "m x checkpoints x chains, column-major; sums of x - MAP, then of the products (i <= j, j-major)",
                            "features" => FEATURES, "start" => "Y_0 = MAP of results/laplace.csv",
                            "factor" => "linear_factor! of ../noise_factor.jl"))
    end
    open(TRACE, "w") do io
        println(io, "T,max_abs_mean_bias,max_abs_relvar,max_se_mean,max_se_relvar," *
                    join(["bias_$i" for i in 1:DIM], ",") * "," * join(["relvar_$i" for i in 1:DIM], ","))
        for jc in 1:NCK
            println(io, join(vcat(jc * NMON * H, STAT[jc, :], ERR[jc, :]), ","))
        end
    end
    logline(@sprintf("%.3e steps in %.1f s; wrote %s and %s", (NBURN + NSTEP) * NCHAIN, time() - t0, OUT, TRACE))
end
