# Writes models/<name>.toml: a 4D Gaussian mixture pi = sum_k w_k N(mu_k, Sigma_k) and the pool of test functions, in
# the format of model.toml (the SGLM-Paper mixture, made by SGLM-Codes/evaluate_coefficients/make_model.jl), so that
# simulate.jl reads it with model=models/<name>.toml. The test functions have the same names as in model.toml, and the
# selected ones are cos_1, bump_well_1 and bump_well_3.
#     weights   proportional to 1, 0.75, 0.75^2, ...
#     means     K points drawn uniformly in the ball of radius R, with pairwise distances at least D (rejection)
#     Sigma_k   random orientation, eigenvalues uniform in [lo, hi]
#
#   julia make_model.jl name K D R lo hi [seed=1]

using LinearAlgebra, Random, Printf

const NAME = ARGS[1]
const K = parse(Int, ARGS[2])
const D = parse(Float64, ARGS[3])
const R = parse(Float64, ARGS[4])
const LO = parse(Float64, ARGS[5])
const HI = parse(Float64, ARGS[6])
const SEED = length(ARGS) >= 7 ? parse(Int, split(ARGS[7], "=")[2]) : 1
@assert K >= 5 "the pool needs at least 5 components (bump_mid_15)"

const OUT = joinpath(@__DIR__, "models", NAME * ".toml")
isfile(OUT) && error("$OUT exists; a model is never overwritten")
mkpath(dirname(OUT))

rng = Xoshiro(SEED)
d = 4
weights = [0.75^(k - 1) for k in 1:K]
weights ./= sum(weights)

means = Vector{Vector{Float64}}()
tries = 0
while length(means) < K
    global tries += 1
    tries < 10^6 || error("cannot place $K means with separation $D in the ball of radius $R")
    v = randn(rng, d)
    p = R * rand(rng)^(1 / d) .* v ./ norm(v)
    all(norm(p .- m) >= D for m in means) && push!(means, p)
end

covs = map(1:K) do k
    Qk = Matrix(qr(randn(rng, d, d)).Q)
    S = Qk * Diagonal(LO .+ (HI - LO) .* rand(rng, d)) * Qk'
    (S + S') / 2
end

unit(v) = v ./ norm(v)
pool = Any[]
push!(pool, ("linear_1", "linear", unit(randn(rng, d)), 0.0, 0.0))
randn(rng, d)  # drawn and unused, so that the test functions below are those of models/*.toml
for (i, r) in enumerate((0.6, 1.0, 1.4))
    push!(pool, ("cos_$i", "cos", r .* unit(randn(rng, d)), 2pi * rand(rng), 0.0))
end
for k in 1:K
    push!(pool, ("bump_well_$k", "bump", means[k], 0.0, 1.0))
end
for (i, j) in ((1, 5), (2, 3))
    push!(pool, ("bump_mid_$(i)$(j)", "bump", (means[i] .+ means[j]) ./ 2, 0.0, 1.0))
end

vec_str(v) = "[" * join((@sprintf("%.15e", x) for x in v), ", ") * "]"

open(OUT, "w") do io
    println(io, "# 4D Gaussian mixture and test functions; written by make_model.jl with")
    println(io, "#   K = $K, D = $D, R = $R, eigenvalues in [$LO, $HI], seed = $SEED")
    println(io, "dim = $d")
    println(io, "selected = [\"cos_1\", \"bump_well_1\", \"bump_well_3\"]")
    println(io)
    println(io, "[mixture]")
    println(io, "weights = ", vec_str(weights))
    println(io, "means = [")
    foreach(m -> println(io, "  ", vec_str(m), ","), means)
    println(io, "]")
    println(io, "covariances = [")
    foreach(S -> println(io, "  [", join((vec_str(S[i, :]) for i in 1:d), ", "), "],"), covs)
    println(io, "]")
    println(io)
    println(io, "# unused by simulate.jl; kept so that model.jl reads the file")
    println(io, "[noise]")
    println(io, "sigma1_sq = 1.0\ns2 = 1.0\nkappa = 1.0")
    println(io)
    println(io, "# type linear: f = a.x;  cos: f = cos(a.x + phase);  bump: f = exp(-|x - a|^2 / (2 width^2))")
    for (name, typ, a, phase, width) in pool
        println(io, "[[test]]\nname = \"$name\"\ntype = \"$typ\"\na = ", vec_str(a))
        println(io, "phase = ", @sprintf("%.15e", phase), "\nwidth = ", @sprintf("%.15e", width))
    end
end
println("wrote $OUT")
