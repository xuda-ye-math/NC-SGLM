# Full gradient LM, the integrator (LM) of NC-SGLM-Paper,
#     Z_k = Y_k + sqrt(h/2) chi_k ,   Y_{k+1} = Y_k - h U'(Z_k) + sqrt(2h) chi_k ,
# for U(x) = x^2/2 + 3 e^{-x^2/2} and f(x) = cos(2x), at h = 2^(-k/2). Each of the NCH chains (one per thread) starts
# at Y_0 = 0, discards a burn-in of time T_BURN, and then accumulates f(Z_k) over the time TCHAIN, that is, TCHAIN/h
# steps. The bias pi_h(f) - pi(f) is the mean over the chains of the time averages minus pi(f) from the quadrature of
# candidates.jl, and its standard error is the standard deviation of the time averages over the chains divided by
# sqrt(NCH).
#
#     julia --project=. -t 32 lm_full.jl [T=2e8] [hexps=1,2,3,4,5,6,7,8] [seed=1]
#
# Output: results/lm_T<T>_seed<seed>/ with progress.log, averages.csv (k, h, chain, average) and copies of lm_full.jl,
# candidates.jl and Project.toml; and tables/lm_bias_T<T>_seed<seed>.csv with, for each k, the step size h, the time T
# of a chain, the number of chains, the steps per chain, pi_h(f), pi(f), the bias, its standard error, the bias divided
# by h^2, its standard error, and the limit K^LM = pi(phi_0''' U''')/24 of the bias divided by h^2.

using Random, Printf, Dates, Base.Threads

include(joinpath(@__DIR__, "candidates.jl"))

const OPT = Dict(String(k) => String(v) for (k, v) in (split(a, "=") for a in ARGS))
@assert issubset(keys(OPT), ("T", "hexps", "seed")) "unknown option in $ARGS"
const TCHAIN = parse(Float64, get(OPT, "T", "2e8"))
const HEXPS = parse.(Int, split(get(OPT, "hexps", "1,2,3,4,5,6,7,8"), ","))
const SEED = parse(Int, get(OPT, "seed", "1"))
const DEPTH = 3.0
const NCH = nthreads()
const T_BURN = 100.0

dU(x) = x - DEPTH * x * exp(-x^2 / 2)
testf(x) = cos(2x)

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

# steps n_from + 1, ..., n_to of one chain from the state y, adding f(Z_k) to s when accumulate is true; the chain
# with heartbeat = true logs its progress at most every 30 seconds
function advance(y, s, n_from, n_to, h, rng, accumulate, heartbeat, label, io)
    a = sqrt(h / 2)
    b = sqrt(2h)
    t_last = time()
    for k in n_from+1:n_to
        chi = randn(rng)
        z = y + a * chi
        accumulate && (s += testf(z))
        y = y - h * dU(z) + b * chi
        if heartbeat && k % (1 << 24) == 0 && time() - t_last > 30
            logline(io, @sprintf("%s  chain 1 at step %.3e of %.3e", label, k, n_to))
            t_last = time()
        end
    end
    return y, s
end

function simulate_lm()
    tag = @sprintf("T%.1e_seed%d", TCHAIN, SEED)
    rundir = joinpath(@__DIR__, "results", "lm_" * tag)
    table = joinpath(@__DIR__, "tables", "lm_bias_" * tag * ".csv")
    isdir(rundir) && error("$rundir exists; a run never writes into the directory of an earlier run")
    isfile(table) && error("$table exists; a run never overwrites an earlier table")
    mkpath(rundir)
    mkpath(dirname(table))
    for file in ("lm_full.jl", "candidates.jl", "Project.toml")
        cp(joinpath(@__DIR__, file), joinpath(rundir, file))
    end
    F = TESTS[findfirst(F -> F.name == "cos(2x)", TESTS)]
    P = doublewell(DEPTH)
    q = integrals(P, F, 1e-4)
    pif = q.pif
    klm = q.A3 / 24
    exact = joinpath(@__DIR__, "tables", "exact_integrals.csv")
    if !isfile(exact)
        qhalf = integrals(P, F, 5e-5)
        check = maximum(abs, (q.A2 - q.A2ibp, q.A3 - q.A3ibp, q.A2 - qhalf.A2, q.A3 - qhalf.A3))
        open(exact, "w") do out
            println(out, "U,f,grid_spacing,pi_f,var_f,pi_phi0pp_Upp,pi_phi0ppp_Uppp,K_LM,K_SG_over_sigma2,check")
            println(out, join(("\"$(P.name)\"", "\"$(F.name)\"", 1e-4, q.pif, q.var, q.A2, q.A3, q.A3 / 24, q.A2 / 4, check), ","))
        end
    end
    acsv = joinpath(rundir, "averages.csv")
    open(io -> println(io, "k,h,chain,average"), acsv, "w")
    open(io -> println(io, "k,h,T,chains,steps_per_chain,pi_h,pi,bias,se,bias_over_h2,se_over_h2,K_LM"), table, "w")
    open(joinpath(rundir, "progress.log"), "w") do io
        logline(io, @sprintf("LM, U(x) = x^2/2 + %g exp(-x^2/2), f(x) = cos(2x), T = %.1e per chain, %d chains, burn-in %.0f, h = 2^(-k/2) for k = %s",
                             DEPTH, TCHAIN, NCH, T_BURN, join(HEXPS, ",")))
        logline(io, @sprintf("pi(f) = %.10f by quadrature, limit K^LM = pi(phi0''' U''')/24 = %.5f, output %s and %s",
                             pif, klm, rundir, table))
        for k in HEXPS
            h = 2.0^(-k / 2)
            label = @sprintf("LM h = 2^(-%d/2)", k)
            N = round(Int, TCHAIN / h)
            nburn = round(Int, T_BURN / h)
            avg = zeros(NCH)
            t0 = time()
            @threads for ch in 1:NCH
                rng = Xoshiro(hash((SEED, k, ch)))
                y, _ = advance(0.0, 0.0, 0, nburn, h, rng, false, false, label, io)
                _, s = advance(y, 0.0, 0, N, h, rng, true, ch == 1, label, io)
                avg[ch] = s / N
            end
            m = sum(avg) / NCH
            se = sqrt(sum((avg .- m) .^ 2) / (NCH - 1)) / sqrt(NCH)
            bias = m - pif
            open(acsv, "a") do out
                for ch in 1:NCH
                    println(out, "$k,$h,$ch,$(avg[ch])")
                end
            end
            open(table, "a") do out
                println(out, join((k, h, TCHAIN, NCH, N, m, pif, bias, se, bias / h^2, se / h^2, klm), ","))
            end
            logline(io, @sprintf("%s  steps per chain %.3e  bias = %+.4e +- %.1e (2 se)  bias/h^2 = %+.5f +- %.5f  %.0f s",
                                 label, N, bias, 2se, bias / h^2, 2se / h^2, time() - t0))
        end
        logline(io, "table written to " * table)
    end
end

simulate_lm()
