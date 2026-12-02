# RC-SGLM, the integrator (NC-SGLM) of NC-SGLM-Paper, in 1D with the non-uniform Gaussian noise
# g(x; xi) = U'(x) + eta(x) xi, xi ~ N(0, 1), eta(x) = 1 + a cos(b x), of Assumption 4, for U(x) = x^2/2 + 3 e^{-x^2/2}
# and f(x) = cos(2x), at h = 2^(-k/2):
#     Z_k = Y_k + sqrt(h/2) chi_k ,   Y_{k+1} = Y_k - h g_P(Z_k) + sqrt(2h) (1 - (h/2) C_P(Y_k))_+^{1/2} chi_k .
# The batch gradient at Z_k and the batch approximation at Y_k use the same batch of P standard Gaussians:
# g_P(Z_k) = U'(Z_k) + eta(Z_k) xibar and C_P(Y_k) = eta(Y_k)^2 Sigma / P, with xibar ~ N(0, 1/P) the mean of the batch and
# (P - 1) Sigma, chi-squared with P - 1 degrees of freedom, independent of xibar (Appendix C.1 of NC-SGLM-Paper). Each
# step draws xibar as one Gaussian of variance 1/P and (P - 1) Sigma as a sum of P - 1 squared standard Gaussians
# independent of xibar, as rc_sglm_uniform.jl does for the uniform noise, so the chain has the law of RC-SGLM with batches of P
# stochastic gradients. Chains, burn-in, time averages and standard errors as in lm_full.jl; the random streams are
# seeded by (seed, a, b, P, k, chain), so that they differ from those of rc_sglm_uniform.jl. The limit of the bias divided by
# h^2 is K^LM + K^SG/P with K^SG = pi(phi_0'' (4 U' C' - 3 C'' + 2 C U''))/8 and C = eta^2 (Theorem 3 of NC-SGLM-Paper),
# computed by nonuniform.jl.
#
#     julia --project=. -t 32 rc_sglm_nonuniform.jl [T=2e8] [Ps=2,4,8,16] [a=0.5] [b=2.0] [hexps=1,2,3,4,5,6,7,8] [seed=1]
#
# Output, for each batch size P, with the label "nonuniform" and the parameters a and b of eta:
# results/rcsglm_nonuniform_a<a>_b<b>_P<P>_T<T>_seed<seed>/ with progress.log, averages.csv (k, h, chain, average) and
# copies of rc_sglm_nonuniform.jl, nonuniform.jl, candidates.jl and Project.toml; and
# tables/rcsglm_bias_nonuniform_a<a>_b<b>_P<P>_T<T>_seed<seed>.csv with, for each k, the step size h, P, a, b, the time
# T of a chain, the number of chains, the steps per chain, pi_h(f), pi(f), the bias, its standard error, the bias
# divided by h^2, its standard error, K^LM, K^SG and the limit K^LM + K^SG/P. If absent,
# tables/exact_integrals_nonuniform_a<a>_b<b>.csv records pi(C), K^SG, its two parts of nonuniform.jl, K^LM and the
# check of nonuniform.jl.

using Random, Printf, Dates, Base.Threads

include(joinpath(@__DIR__, "nonuniform.jl"))

const OPT = Dict(String(k) => String(v) for (k, v) in (split(a, "=") for a in ARGS))
@assert issubset(keys(OPT), ("T", "Ps", "a", "b", "hexps", "seed")) "unknown option in $ARGS"
const TCHAIN = parse(Float64, get(OPT, "T", "2e8"))
const PS = parse.(Int, split(get(OPT, "Ps", "2,4,8,16"), ","))
const AETA = parse(Float64, get(OPT, "a", "0.5"))
const BETA = parse(Float64, get(OPT, "b", "2.0"))
const HEXPS = parse.(Int, split(get(OPT, "hexps", "1,2,3,4,5,6,7,8"), ","))
const SEED = parse(Int, get(OPT, "seed", "1"))
const DEPTH = 3.0
const NCH = nthreads()
const T_BURN = 100.0
@assert all(>=(2), PS) "the batch size P must be at least 2"

dU(x) = x - DEPTH * x * exp(-x^2 / 2)
testf(x) = cos(2x)
eta(x) = 1 + AETA * cos(BETA * x)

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
function advance(y, s, n_from, n_to, h, P, rng, accumulate, heartbeat, label, io)
    a = sqrt(h / 2)
    b = sqrt(2h)
    c = 1 / sqrt(P)
    e = h / (2P * (P - 1))
    t_last = time()
    for k in n_from+1:n_to
        chi = randn(rng)
        z = y + a * chi
        accumulate && (s += testf(z))
        q = 0.0
        for _ in 1:P-1
            q += randn(rng)^2
        end
        y = y - h * (dU(z) + eta(z) * c * randn(rng)) + b * sqrt(max(1 - e * eta(y)^2 * q, 0.0)) * chi
        if heartbeat && k % (1 << 24) == 0 && time() - t_last > 30
            logline(io, @sprintf("%s  chain 1 at step %.3e of %.3e", label, k, n_to))
            t_last = time()
        end
    end
    return y, s
end

noisetag() = @sprintf("nonuniform_a%g_b%g", AETA, BETA)
tag(P) = @sprintf("%s_P%d_T%.1e_seed%d", noisetag(), P, TCHAIN, SEED)
rundir(P) = joinpath(@__DIR__, "results", "rcsglm_" * tag(P))
table(P) = joinpath(@__DIR__, "tables", "rcsglm_bias_" * tag(P) * ".csv")

function simulate_rcsglm(P, pif, klm, ksg)
    dir = rundir(P)
    tab = table(P)
    limit = klm + ksg / P
    mkpath(dir)
    for file in ("rc_sglm_nonuniform.jl", "nonuniform.jl", "candidates.jl", "Project.toml")
        cp(joinpath(@__DIR__, file), joinpath(dir, file))
    end
    acsv = joinpath(dir, "averages.csv")
    open(io -> println(io, "k,h,chain,average"), acsv, "w")
    open(io -> println(io, "k,h,P,a,b,T,chains,steps_per_chain,pi_h,pi,bias,se,bias_over_h2,se_over_h2,K_LM,K_SG,limit"), tab, "w")
    open(joinpath(dir, "progress.log"), "w") do io
        logline(io, @sprintf("RC-SGLM, U(x) = x^2/2 + %g exp(-x^2/2), f(x) = cos(2x), g = U' + eta xi with eta(x) = 1 + %g cos(%g x), P = %d, T = %.1e per chain, %d chains, burn-in %.0f, h = 2^(-k/2) for k = %s",
                             DEPTH, AETA, BETA, P, TCHAIN, NCH, T_BURN, join(HEXPS, ",")))
        logline(io, @sprintf("pi(f) = %.10f by quadrature, limit K^LM + K^SG/P = %.5f + (%.5f)/%d = %.5f, output %s and %s",
                             pif, klm, ksg, P, limit, dir, tab))
        for k in HEXPS
            h = 2.0^(-k / 2)
            label = @sprintf("RC-SGLM nonuniform P = %d  h = 2^(-%d/2)", P, k)
            N = round(Int, TCHAIN / h)
            nburn = round(Int, T_BURN / h)
            avg = zeros(NCH)
            t0 = time()
            @threads for ch in 1:NCH
                rng = Xoshiro(hash((SEED, AETA, BETA, P, k, ch)))
                y, _ = advance(0.0, 0.0, 0, nburn, h, P, rng, false, false, label, io)
                _, s = advance(y, 0.0, 0, N, h, P, rng, true, ch == 1, label, io)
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
            open(tab, "a") do out
                println(out, join((k, h, P, AETA, BETA, TCHAIN, NCH, N, m, pif, bias, se, bias / h^2, se / h^2, klm, ksg, limit), ","))
            end
            logline(io, @sprintf("%s  steps per chain %.3e  bias = %+.4e +- %.1e (2 se)  bias/h^2 = %+.5f +- %.5f  limit %.5f  %.0f s",
                                 label, N, bias, 2se, bias / h^2, 2se / h^2, limit, time() - t0))
        end
        logline(io, "table written to " * tab)
    end
end

function main()
    for P in PS
        isdir(rundir(P)) && error("$(rundir(P)) exists; a run never writes into the directory of an earlier run")
        isfile(table(P)) && error("$(table(P)) exists; a run never overwrites an earlier table")
    end
    mkpath(joinpath(@__DIR__, "tables"))
    F = TESTS[findfirst(F -> F.name == "cos(2x)", TESTS)]
    pif = integrals(doublewell(DEPTH), F, 1e-4).pif
    r = coefficients(AETA, BETA, 1e-4)
    exact = joinpath(@__DIR__, "tables", "exact_integrals_" * noisetag() * ".csv")
    if !isfile(exact)
        s = coefficients(AETA, BETA, 5e-5)
        check = max(abs(r.ksg - r.ksg_ibp), abs(r.ksg - s.ksg))
        open(exact, "w") do out
            println(out, "U,f,eta,grid_spacing,pi_C,K_SG,K_SG_C_part,K_SG_derivative_part,K_LM,check")
            println(out, join(("\"x^2/2 + 3 exp(-x^2/2)\"", "\"cos(2x)\"", "\"1 + $AETA cos($BETA x)\"", 1e-4,
                               r.meanC, r.ksg, r.ksg_c, r.ksg_deriv, r.klm, check), ","))
        end
    end
    for P in PS
        simulate_rcsglm(P, pif, r.klm, r.ksg)
    end
end

main()
