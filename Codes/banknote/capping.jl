# Frequency of the capping condition h lambda_max(Chat_P(θ; xi)) > 2 under the posterior, from the NUTS draws.
#
#   julia --project=. -t 32 capping.jl   > results/capping.log
#
# Chat_P(θ; xi) is the batch estimate of C(θ)/P of ../noise_factor.jl (centered gradients n grad ell_i over P(P-1)) with
# a batch of P indices drawn uniformly with replacement. For 10^5 NUTS draws of data/nuts_reference/samples.f64 (every
# 640th draw) and one batch per draw, the frequency of h lambda_max > 2 and of h lambda_max > 4 (where the linear form
# I - (h/4) Chat_P of CC-SGLM is no longer positive definite) for P = 16, ..., 512 and h = 2^-6, ..., 2^-11, and the
# quantiles of h lambda_max for h = 2^-9.

include("model.jl")
include(joinpath(@__DIR__, "..", "noise_factor.jl"))
using .Banknote
using LinearAlgebra, Random, Statistics, Printf, TOML, Base.Threads

BLAS.set_num_threads(1)
const D = load_data(joinpath(@__DIR__, "data", "data_banknote_authentication.txt"))
const N = size(D.X, 1)
const DIM = size(D.X, 2)
const REF = joinpath(@__DIR__, "data", "nuts_reference")
meta = TOML.parsefile(joinpath(REF, "meta.toml"))
total = meta["n_per_chain"] * meta["chains"]
const NDRAW = 100_000
const STRIDE = total ÷ NDRAW
S = reshape(read!(joinpath(REF, "samples.f64"), zeros(DIM * total)), DIM, total)[:, STRIDE:STRIDE:STRIDE * NDRAW]
const PS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
const KS = 6:11

L = zeros(NDRAW, length(PS))
@threads for j in 1:NDRAW
    rng = Xoshiro(97_000_000 + j)
    gi = zeros(DIM)
    for (q, P) in enumerate(PS)
        G = zeros(DIM, P)
        for p in 1:P
            datum_grad!(gi, D, view(S, :, j), rand(rng, 1:N))
            G[:, p] .= N .* gi
        end
        A = centered_gradients(G)
        L[j, q] = eigmax(Symmetric(A * A'))
    end
end
@printf("%d NUTS draws (every %d-th), one batch each; frequency of h lambda_max(Chat_P) > 2 [> 4]\n", NDRAW, STRIDE)
@printf("%6s %s\n", "P", join([@sprintf("%18s", "h = 2^-$k") for k in KS]))
for (q, P) in enumerate(PS)
    @printf("%6d %s\n", P, join([@sprintf("%9.4f [%6.4f]", mean(2.0^-k .* L[:, q] .> 2), mean(2.0^-k .* L[:, q] .> 4)) for k in KS]))
end
println("quantiles 0.5, 0.9, 0.99, 0.999 of h lambda_max(Chat_P) for h = 2^-9:")
for (q, P) in enumerate(PS)
    @printf("%6d %s\n", P, join([@sprintf("%8.3f", quantile(2.0^-9 .* L[:, q], u)) for u in (0.5, 0.9, 0.99, 0.999)]))
end
