# Numerical bias of SGLD, CC-SGLD, SGLM and RC-SGLM on the 4D Gaussian mixture of SGLM-Paper (model.toml and model.jl,
# copied unchanged from SGLM-Codes/evaluate_coefficients), with the stochastic gradient
#     g(x; xi) = grad U(x) + xi V(x),   xi ~ N(0, SIG^2),
# so that the gradient noise has the covariance C(x) = SIG^2 V(x) V(x)^T, unbounded in x. The vector field V is set by
# the option noise:
#     grad   V(x) = grad U(x), the random potential (1 + xi) U(x)
#     x      V(x) = x
#     rot    V(x) = R x, R the rotation by pi/2 in the (x1, x2) and in the (x3, x4) planes, so that V(x) is orthogonal to x
#     xsin   V(x)_i = x_i sin(FREQ x_i), oscillating with the frequency FREQ (option freq); its derivative grows like
#            FREQ |x|, so the bound on the derivative of g in Assumption ass: g of NC-SGLM-Paper does not hold
#
# A batch xi^(1), ..., xi^(P) gives the batch gradient g_P(x) = grad U(x) + m V(x), m the mean of the xi^(p), and the
# batch approximation of C(x)/P, Chat_P(x) = s^2 V(x) V(x)^T / P, s^2 the sample variance of the xi^(p)
# ((eq: covariance approximation) of NC-SGLM-Paper). With chi_k ~ N(0, I_4), the methods and their numbers of
# stochastic gradients per step are
#     SGLD    P    Z_{k+1} = Z_k - h g_P(Z_k) + sqrt(2h) chi_k
#     CC-SGLD 2P   Z_{k+1} = Z_k - h g_P(Z_k) + sqrt(2h) (I - h Chat_P(Z_k; xi')/4) chi_k,  xi' a fresh batch of size P
#     RC-SGLD P    Z_{k+1} = Z_k - h g_P(Z_k) + sqrt(2h) S chi_k,  S = (I - h Chat_P(Z_k; xi)/2)_+^(1/2), with the batch
#                  xi of g_P(Z_k)
#     SGLM    P    Z_k = Y_k + sqrt(h/2) chi_k,  Y_{k+1} = Y_k - h g_P(Z_k) + sqrt(2h) chi_k
#     CC-SGLM 2P   Z_k = Y_k + sqrt(h/2) chi_k,  Y_{k+1} = Y_k - h g_P(Z_k) + sqrt(2h) (I - h Chat_P(Y_k; xi')/4) chi_k,
#                  xi' a fresh batch of size P
#     RC-SGLM 2P   Z_k = Y_k + sqrt(h/2) chi_k,  Y_{k+1} = Y_k - h g_P(Z_k) + sqrt(2h) S chi_k,
#                  S = (I - h Chat_P(Y_k; xi)/2)_+^(1/2), with the same batch xi at Z_k and at Y_k
# and the samples are Z_k; they are (eq: cc sgld), (eq: nc sgld), (eq: cc sglm) and (eq: nc sglm) of NC-SGLM-Paper.
# Das et al. (2023, Section 5.4) estimate the
# covariance from a fresh batch of B pairs, (1/(2B^2)) sum_j (g(x; xi_j) - g(x; xi_j'))^{(x)2}, at 3B gradients per
# step; the fresh batch of size P used here costs 2P, and for P = 2 it is their estimator with one pair. Their switch
# to Chat = 0 needs an almost sure bound on the gradient noise, which xi V(x) with Gaussian xi does not have, so
# CC-SGLD runs without it. Chat_P has rank one, so S chi = chi + (sqrt(max(1 - h lam/2, 0)) - 1) (u.chi) u with
# lam = s^2 |V(Y_k)|^2 / P and u = V(Y_k) / |V(Y_k)|, which is the noise factor (eq: noise factor).
# At the start, both closed forms are compared with noise_factor_lowrank and linear_factor of ../noise_factor.jl at
# random states and batches, and the run stops if they differ by more than 1e-12 relatively.
#
# For every step size h = 2^-hexp and every method with its batch size, one chain per thread, started from an exact
# sample of pi, runs a burn-in of time T_BURN and then the time T in NBLOCKS blocks, and accumulates the time averages
# over Z_k of the test functions of model.toml (all of them, or those of the option tests=f,g,...), whose expectations
# under pi are explicit. The exponents hexp may be fractional (hexps=4,3.5,3), and the configurations run in the order
# of hexps, then of configs. Every quantity is keyed by hexp, never by the value of h, which for a fractional hexp is
# irrational; a chain runs round(T/h/NBLOCKS) steps per block, so its time average is over N = NBLOCKS round(T/h/NBLOCKS)
# steps, the time N h differs from T by at most NBLOCKS h / 2, and N is written with every time average. A chain that leaves
# |Z_k| < BLOWUP, checked every CHECK_EVERY steps, is stopped and reported as diverged (NaN); for CC-SGLD and CC-SGLM
# the first diverged chain also aborts the other chains of its configuration (NaN, reported as aborted). Output in OUT/run_T<T>_<noise>_sig<SIG>_seed<SEED>[_<name>]/:
#     run.toml       the parameters, the start and finish times and the wall time of every configuration
#     averages.csv   one row per method, P, h, chain and test function: the time average over the time T, and the
#                    number N of steps it averages over
#     blocks.csv     one row per method, P, h, chain, block and test function: the time average over the block
#     summary.csv    one row per method, P, h and test function: bias over the chains that did not diverge, its
#                    standard error (from the spread of the chain averages), and the number of such chains
#     progress.log   the progress lines, also printed to stdout: chain 1 of every configuration reports each block,
#                    and within a block at least every PROGRESS_SECONDS
# and copies of simulate.jl, model.jl, the model (as model.toml), ../noise_factor.jl, Project.toml and Manifest.toml. Runs with different seeds are
# independent and are pooled by table.py, so a longer total time is obtained by adding seeds.
#
#   julia --project=. -t 32 simulate.jl [T=2.5e7] [model=model.toml] [noise=grad] [freq=1.0] [sig=1.0] [seed=1] [hexps=1,2,3,4]
#       [configs=SGLD:4,CC-SGLD:2,SGLM:4,RC-SGLM:2,RC-SGLM:8,SGLM:16] [tests=f,g,...] [out=results] [name=...]

include(joinpath(@__DIR__, "model.jl"))
using .Model
include(joinpath(@__DIR__, "..", "noise_factor.jl"))
using Random, Printf, Dates, Base.Threads

const T_BURN = 200.0
const NBLOCKS = 20
const BLOWUP = 1e6
const CHECK_EVERY = 1000                     # steps between two divergence checks of a chain
const ABORT_ALL = ("CC-SGLD", "CC-SGLM")     # one diverged chain aborts every chain of the configuration
const REPORT_EVERY = 1                       # chain 1 reports every REPORT_EVERY blocks
const PROGRESS_SECONDS = 30.0                # and, within a block, at least every PROGRESS_SECONDS
# methods 1 to 3 advance Z_k (SGLD), 4 to 6 advance Y_k (SGLM); the correction is (method - 1) % 3: 0 none,
# 1 the linear factor with a fresh batch (CC), 2 the noise factor with the batch of g_P (RC)
const METHODS = ("SGLD", "CC-SGLD", "RC-SGLD", "SGLM", "CC-SGLM", "RC-SGLM")
const DOUBLE_COST = ("CC-SGLD", "CC-SGLM", "RC-SGLM")       # 2P stochastic gradients per step

const OPT = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
@assert issubset(keys(OPT), ("T", "model", "noise", "freq", "sig", "seed", "hexps", "configs", "tests", "out", "name")) "unknown option in $ARGS"
const MODEL = abspath(joinpath(@__DIR__, get(OPT, "model", "model.toml")))
const MODELNAME = splitext(basename(MODEL))[1]
const T = parse(Float64, get(OPT, "T", "2.5e7"))
const NOISE = Symbol(get(OPT, "noise", "grad"))
@assert NOISE in (:grad, :x, :rot, :xsin) "unknown noise $NOISE"
const FREQ = parse(Float64, get(OPT, "freq", "1.0"))
const SIG = parse(Float64, get(OPT, "sig", "1.0"))
const SEED = parse(Int, get(OPT, "seed", "1"))
const HEXPS = parse.(Float64, split(get(OPT, "hexps", "1,2,3,4"), ","))
const CONFIGS = [(String(split(c, ":")[1]), parse(Int, split(c, ":")[2]))
                 for c in split(get(OPT, "configs", "SGLD:4,CC-SGLD:2,SGLM:4,RC-SGLM:2,RC-SGLM:8,SGLM:16"), ",")]
const OUTROOT = abspath(get(OPT, "out", joinpath(@__DIR__, "results")))
const NAME = get(OPT, "name", "")
@assert all(c -> c[1] in METHODS && c[2] >= 2, CONFIGS) "unknown method or P < 2 in $CONFIGS"
const NCH = nthreads()

const mix, alltests, _, selected = load_model(MODEL)
# the evaluated test functions: all of model.toml, or those of the option tests, in the order of model.toml
const TESTNAMES = haskey(OPT, "tests") ? String.(split(OPT["tests"], ",")) : [t.name for t in alltests]
@assert all(n -> any(t -> t.name == n, alltests), TESTNAMES) "unknown test function in $TESTNAMES"
const tests = [t for t in alltests if t.name in TESTNAMES]
# the test functions whose bias the progress lines show: the selected ones, or those of the option tests
const SHOWN = haskey(OPT, "tests") ? TESTNAMES : selected
const NF = length(tests)
const EXACT = [exact_mean(f, mix) for f in tests]

@inline dot4(a::V4, b::V4) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4]
@inline axpy4(s, a::V4, b::V4) = (b[1] + s * a[1], b[2] + s * a[2], b[3] + s * a[3], b[4] + s * a[4])
@inline randn4(rng) = (randn(rng), randn(rng), randn(rng), randn(rng))
@inline gradU(x::V4) = potential(mix, x)[2]

# the vector field V of the gradient noise xi V(x), given x and g = grad U(x)
@inline function noiseV(x::V4, g::V4)
    NOISE === :grad && return g
    NOISE === :x && return x
    NOISE === :rot && return (-x[2], x[1], -x[4], x[3])
    return (x[1] * sin(FREQ * x[1]), x[2] * sin(FREQ * x[2]), x[3] * sin(FREQ * x[3]), x[4] * sin(FREQ * x[4]))
end

# mean and sample variance of a batch of P draws of xi ~ N(0, SIG^2)
@inline function batch(rng, P::Int)
    s1 = 0.0
    s2 = 0.0
    for _ in 1:P
        x = SIG * randn(rng)
        s1 += x
        s2 += x * x
    end
    m = s1 / P
    return m, (s2 - P * m * m) / (P - 1)
end

# (I - h Chat_P/4) chi for Chat_P = s2 v v' / P, the linear form of CC-SGLD
@inline cc_noise(v::V4, s2, P, h, chi::V4) = axpy4(-h * s2 / (4P) * dot4(v, chi), v, chi)

# (I - h Chat_P/2)_+^(1/2) chi for Chat_P = s2 v v' / P, the noise factor of RC-SGLM
@inline function nc_noise(v::V4, s2, P, h, chi::V4)
    n2 = dot4(v, v)
    n2 > 0 || return chi
    c = sqrt(max(1 - h * s2 * n2 / (2P), 0.0)) - 1
    return axpy4(c * dot4(v, chi) / n2, v, chi)
end

# largest relative difference between the closed forms and ../noise_factor.jl, with the batch matrix
# G = (g(x; xi^(1)), ..., g(x; xi^(P))), at random states, batches and step sizes, including clipped factors
function check_noise_factors(rng)
    err = 0.0
    for _ in 1:200, P in (2, 8), h in (2.0^-4, 0.5, 4.0)
        x = 3 .* randn4(rng)
        g = gradU(x)
        v = noiseV(x, g)
        xi = SIG .* randn(rng, P)
        m = sum(xi) / P
        s2 = sum((xi .- m) .^ 2) / (P - 1)
        G = [g[i] + xi[p] * v[i] for i in 1:4, p in 1:P]
        chi = randn4(rng)
        for (mine, ref) in ((nc_noise(v, s2, P, h, chi), noise_factor_lowrank(G, collect(chi), h)),
                            (cc_noise(v, s2, P, h, chi), linear_factor(G, collect(chi), h)))
            err = max(err, maximum(abs.(collect(mine) .- ref)) / max(maximum(abs, ref), 1.0))
        end
    end
    return err
end

function sample_pi(rng)
    k = something(findfirst(>=(rand(rng)), cumsum(mix.w)), length(mix.w))
    z = randn4(rng)
    L = mix.chol[k]
    return ntuple(i -> mix.mu[k][i] + L[i][1] * z[1] + L[i][2] * z[2] + L[i][3] * z[3] + L[i][4] * z[4], 4)
end

# one step of the method from the state x (Z_k for the SGLD methods, Y_k for the SGLM methods); returns the new
# state and the sample Z_k
@inline function step(method::Int, P::Int, h::Float64, x::V4, rng)
    chi = randn4(rng)
    corr = (method - 1) % 3
    if method <= 3
        g = gradU(x)
        v = noiseV(x, g)
        m, s2 = batch(rng, P)
        noise = corr == 0 ? chi : corr == 1 ? cc_noise(v, batch(rng, P)[2], P, h, chi) : nc_noise(v, s2, P, h, chi)
        return axpy4(sqrt(2h), noise, axpy4(-h, axpy4(m, v, g), x)), x
    else
        z = axpy4(sqrt(h / 2), chi, x)
        g = gradU(z)
        m, s2 = batch(rng, P)
        noise = chi
        if corr > 0
            vy = NOISE === :grad ? gradU(x) : noiseV(x, g)
            noise = corr == 1 ? cc_noise(vy, batch(rng, P)[2], P, h, chi) : nc_noise(vy, s2, P, h, chi)
        end
        return axpy4(sqrt(2h), noise, axpy4(-h, axpy4(m, noiseV(z, g), g), x)), z
    end
end

# time averages of the test functions over Z_k in each block after the burn-in, an NF x NBLOCKS matrix, and the status
# of the chain: 0 completed, 1 diverged (left |Z_k| < BLOWUP, checked every CHECK_EVERY steps), 2 aborted because
# another chain of the configuration diverged (only if abortall); the matrix is NaN unless the status is 0
function run_chain(method::Int, P::Int, h::Float64, rng, report, label, io, abort, abortall::Bool)
    nburn = round(Int, T_BURN / h)
    nblock = round(Int, T / h / NBLOCKS)
    nan = fill(NaN, NF, NBLOCKS)
    x = sample_pi(rng)
    for i in 1:nburn
        x, _ = step(method, P, h, x, rng)
        if i % CHECK_EVERY == 0
            if !(maximum(abs, x) < BLOWUP)
                abortall && (abort[] = true)
                return nan, 1
            end
            abortall && abort[] && return nan, 2
        end
    end
    avg = zeros(NF, NBLOCKS)
    sums = zeros(NF)
    tlast = time()
    for b in 1:NBLOCKS
        fill!(sums, 0.0)
        @inbounds for i in 1:nblock
            x, z = step(method, P, h, x, rng)
            for t in 1:NF
                sums[t] += evalf(tests[t], z)
            end
            if i % CHECK_EVERY == 0
                if !(maximum(abs, x) < BLOWUP)
                    abortall && (abort[] = true)
                    return nan, 1
                end
                abortall && abort[] && return nan, 2
                if report && time() - tlast > PROGRESS_SECONDS
                    tlast = time()
                    logline(io, @sprintf("%s  block %2d/%d  %3.0f%%", label, b, NBLOCKS, 100 * i / nblock))
                end
            end
        end
        if !(maximum(abs, x) < BLOWUP)
            abortall && (abort[] = true)
            return nan, 1
        end
        avg[:, b] .= sums ./ nblock
        if report && b % REPORT_EVERY == 0
            logline(io, @sprintf("%s  block %2d/%d", label, b, NBLOCKS))
            tlast = time()
        end
    end
    return avg, 0
end

const LOCK = ReentrantLock()
function logline(io, s)
    line = "[" * Dates.format(now(), "HH:MM:SS") * "] " * s
    lock(LOCK) do
        println(line)
        flush(stdout)
        println(io, line)
        flush(io)
    end
end

function main()
    noisename = NOISE === :xsin ? @sprintf("xsin%.1f", FREQ) : String(NOISE)
    modeltag = MODELNAME == "model" ? "" : MODELNAME * "_"
    rundir = joinpath(OUTROOT, @sprintf("run_T%.1e_%s%s_sig%.1f_seed%d", T, modeltag, noisename, SIG, SEED) *
                               (isempty(NAME) ? "" : "_" * NAME))
    isdir(rundir) && error("$rundir exists; a run never writes into the directory of an earlier run")
    mkpath(rundir)
    for f in ("simulate.jl", "model.jl", "Project.toml", "Manifest.toml")
        cp(joinpath(@__DIR__, f), joinpath(rundir, f))
    end
    cp(MODEL, joinpath(rundir, "model.toml"))
    cp(joinpath(@__DIR__, "..", "noise_factor.jl"), joinpath(rundir, "noise_factor.jl"))
    rtoml = joinpath(rundir, "run.toml")
    open(rtoml, "w") do f
        println(f, "command = \"julia --project=. -t $NCH simulate.jl $(join(ARGS, " "))\"")
        println(f, "model = \"$MODEL\"")
        println(f, "t_chain = $T\nnoise = \"$NOISE\"\nfreq = $FREQ\nsig = $SIG\nseed = $SEED\nchains = $NCH\nt_burn = $T_BURN\nblocks = $NBLOCKS")
        println(f, "configs = [", join(("\"$(c[1]):$(c[2])\"" for c in CONFIGS), ", "), "]")
        println(f, "hexps = [", join(HEXPS, ", "), "]")
        println(f, "started = \"$(now())\"")
    end
    acsv = joinpath(rundir, "averages.csv")
    bcsv = joinpath(rundir, "blocks.csv")
    scsv = joinpath(rundir, "summary.csv")
    open(io -> println(io, "method,P,evals,hexp,h,chain,test,average,exact,steps"), acsv, "w")
    open(io -> println(io, "method,P,evals,hexp,h,chain,block,test,average"), bcsv, "w")
    open(io -> println(io, "method,P,evals,hexp,h,test,selected,bias,se,chains_ok,exact"), scsv, "w")
    walls = String[]
    open(joinpath(rundir, "progress.log"), "w") do io
        logline(io, @sprintf("T = %.2e per chain, %d chains, burn-in %.0f, g(x; xi) = grad U(x) + xi V(x), V: %s, xi ~ N(0, %.1f^2)",
                             T, NCH, T_BURN, noisename, SIG))
        logline(io, "configs " * join(("$(c[1]):$(c[2])" for c in CONFIGS), ", ") * ", hexps " * join(HEXPS, ",") *
                    ", output " * rundir)
        err = check_noise_factors(Xoshiro(SEED))
        logline(io, @sprintf("noise factors against noise_factor.jl: largest relative difference %.1e", err))
        err <= 1e-12 || error("the closed-form noise factors differ from noise_factor.jl by $err")
        for hexp in HEXPS, (mname, P) in CONFIGS
            method = findfirst(==(mname), METHODS)
            h = 2.0^(-hexp)
            evals = mname in DOUBLE_COST ? 2P : P
            nsteps = NBLOCKS * round(Int, T / h / NBLOCKS)    # the steps of a time average, as in run_chain
            label = @sprintf("%-7s P = %2d  h = 2^-%g", mname, P, hexp)
            blk = Vector{Matrix{Float64}}(undef, NCH)
            status = zeros(Int, NCH)
            abort = Threads.Atomic{Bool}(false)
            abortall = mname in ABORT_ALL
            t0 = time()
            @threads for ch in 1:NCH
                rng = Xoshiro(hash((SEED, mname, P, hexp, ch)))
                blk[ch], status[ch] = run_chain(method, P, h, rng, ch == 1, label, io, abort, abortall)
            end
            avg = [sum(blk[ch][t, :]) / NBLOCKS for ch in 1:NCH, t in 1:NF]
            ok = [ch for ch in 1:NCH if !isnan(avg[ch, 1])]
            n = length(ok)
            open(acsv, "a") do f
                for ch in 1:NCH, t in 1:NF
                    println(f, "$mname,$P,$evals,$hexp,$h,$ch,$(tests[t].name),$(avg[ch, t]),$(EXACT[t]),$nsteps")
                end
            end
            open(bcsv, "a") do f
                for ch in 1:NCH, b in 1:NBLOCKS, t in 1:NF
                    println(f, "$mname,$P,$evals,$hexp,$h,$ch,$b,$(tests[t].name),$(blk[ch][t, b])")
                end
            end
            push!(walls, @sprintf("\"%s:%d:%g\" = %.1f", mname, P, hexp, time() - t0))
            bias = [n > 0 ? sum(avg[ok, t]) / n - EXACT[t] : NaN for t in 1:NF]
            se = [n > 1 ? sqrt(sum((avg[ok, t] .- sum(avg[ok, t]) / n) .^ 2) / (n - 1) / n) : NaN for t in 1:NF]
            open(scsv, "a") do f
                for t in 1:NF
                    sel = Int(tests[t].name in selected)
                    println(f, "$mname,$P,$evals,$hexp,$h,$(tests[t].name),$sel,$(bias[t]),$(se[t]),$n,$(EXACT[t])")
                end
            end
            parts = [@sprintf("%s %+.2e±%.1e", tests[t].name, bias[t], se[t]) for t in 1:NF if tests[t].name in SHOWN]
            logline(io, @sprintf("done %s  diverged %d/%d, aborted %d  %.0f s | ", label, count(==(1), status), NCH,
                                 count(==(2), status), time() - t0) * join(parts, " | "))
        end
        logline(io, "finished: " * scsv)
    end
    open(rtoml, "a") do f
        println(f, "finished = \"$(now())\"\n\n[wall_seconds]")
        foreach(w -> println(f, w), walls)
    end
end

main()
