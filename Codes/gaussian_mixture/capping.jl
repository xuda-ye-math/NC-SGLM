# Probability that the noise factor of RC-SGLM is capped in a step, for the stochastic gradient g(x; xi) = grad U(x) +
# xi V(x), xi ~ N(0, SIG^2), with V(x)_i = x_i sin(FREQ x_i) (noise=xsin of simulate.jl), under exact samples of the
# mixture pi of the model, an approximation of the law of Y_k. In a step, Chat_P(Y_k; xi) = s^2 V(Y_k) V(Y_k)^T / P, s^2
# the sample variance of the batch, and the noise factor (I - h Chat_P/2)_+^(1/2) is capped exactly when
#     lambda_max(Chat_P(Y_k; xi)) = s^2 |V(Y_k)|^2 / P > 2/h      ((eq: capping condition) of NC-SGLM-Paper).
# Since (P - 1) s^2 / SIG^2 is chi-square with P - 1 degrees of freedom and independent of Y_k, the probability given
# Y_k = y is the chi-square tail at c(y) = 2 P (P - 1) / (h SIG^2 |V(y)|^2), the regularized upper incomplete gamma
# function Q((P - 1)/2, c(y)/2); the capping probability is its mean over N exact samples y of pi, with the standard
# error from the spread of the conditional probabilities. The same samples serve every batch size and step size.
# Writes results/capping_<model>_xsin<FREQ>_sig<SIG>_seed<SEED>.csv, one row per P and hexp (h = 2^-hexp): the
# probability, its standard error and N; a progress line at least every PROGRESS_SECONDS.
#
#   julia --project=. capping.jl [model=models/multi10.toml] [freq=1.0] [sig=1.0] [seed=1] [n=1e8] [P=2,4,8]
#       [hexps=1,1.5,2,2.5,3,3.5,4]

include(joinpath(@__DIR__, "model.jl"))
using .Model
using Random, Printf, SpecialFunctions

const PROGRESS_SECONDS = 30.0

const OPT = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
@assert issubset(keys(OPT), ("model", "freq", "sig", "seed", "n", "P", "hexps")) "unknown option in $ARGS"
const MODEL = abspath(joinpath(@__DIR__, get(OPT, "model", "models/multi10.toml")))
const FREQ = parse(Float64, get(OPT, "freq", "1.0"))
const SIG = parse(Float64, get(OPT, "sig", "1.0"))
const SEED = parse(Int, get(OPT, "seed", "1"))
const N = round(Int, parse(Float64, get(OPT, "n", "1e8")))
const PS = parse.(Int, split(get(OPT, "P", "2,4,8"), ","))
const HEXPS = parse.(Float64, split(get(OPT, "hexps", "1,1.5,2,2.5,3,3.5,4"), ","))

const mix, _, _, _ = load_model(MODEL)

function sample_pi(rng)
    k = something(findfirst(>=(rand(rng)), cumsum(mix.w)), length(mix.w))
    z = (randn(rng), randn(rng), randn(rng), randn(rng))
    L = mix.chol[k]
    return ntuple(i -> mix.mu[k][i] + L[i][1] * z[1] + L[i][2] * z[2] + L[i][3] * z[3] + L[i][4] * z[4], 4)
end

# |V(x)|^2 for V(x)_i = x_i sin(FREQ x_i)
v2(x) = sum((x[i] * sin(FREQ * x[i]))^2 for i in 1:4)

function main()
    out = joinpath(@__DIR__, "results",
                   @sprintf("capping_%s_xsin%.1f_sig%.1f_seed%d.csv", splitext(basename(MODEL))[1], FREQ, SIG, SEED))
    @printf("capping probabilities of RC-SGLM, %d exact samples of %s, xsin%.1f, sig %.1f, seed %d, P = %s, hexps = %s\n",
            N, MODEL, FREQ, SIG, SEED, join(PS, ","), join(HEXPS, ","))
    flush(stdout)
    keys = [(P, k) for P in PS for k in HEXPS]
    s1 = zeros(length(keys))
    s2 = zeros(length(keys))
    rng = Xoshiro(SEED)
    t0 = time()
    tlast = t0
    for j in 1:N
        a = v2(sample_pi(rng))
        for (i, (P, k)) in enumerate(keys)
            q = a > 0 ? gamma_inc((P - 1) / 2, P * (P - 1) * 2.0^k / (SIG^2 * a))[2] : 0.0
            s1[i] += q
            s2[i] += q * q
        end
        if time() - tlast >= PROGRESS_SECONDS
            tlast = time()
            @printf("[%s] %d / %d samples, %.0f s\n", Libc.strftime("%H:%M:%S", time()), j, N, tlast - t0)
            flush(stdout)
        end
    end
    open(out, "w") do f
        println(f, "P,hexp,h,probability,se,n")
        for (i, (P, k)) in enumerate(keys)
            p = s1[i] / N
            se = sqrt(max(s2[i] / N - p^2, 0.0) / (N - 1))
            @printf(f, "%d,%g,%.17g,%.17g,%.17g,%d\n", P, k, 2.0^-k, p, se, N)
            @printf("P = %d  h = 2^-%-4g  capped %.4e +- %.1e\n", P, k, p, se)
        end
    end
    @printf("[%s] written %s in %.0f s\n", Libc.strftime("%H:%M:%S", time()), out, time() - t0)
end

main()
