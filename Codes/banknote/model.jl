# Bayesian logistic regression on the UCI Banknote Authentication data, data/data_banknote_authentication.txt.
#
#   data      n = 1372 images of genuine and forged banknotes (UCI Machine Learning Repository, data set 267); the label
#             y_i in {0, 1} is the class of the file; the 4 inputs are the variance, skewness, curtosis and entropy of the
#             wavelet-transformed image, each standardized, and a constant 1 for the intercept, so x_i in R^5
#   target    pi(θ) ∝ exp(-U(θ)), θ in R^5,
#             U(θ) = sum_i ell_i(θ) + |θ|^2 / (2 sigma0^2),  ell_i(θ) = log(1 + exp(x_i.θ)) - y_i x_i.θ,
#             prior N(0, sigma0^2 I) with sigma0^2 = 1
#   gradient  grad ell_i = (s(x_i.θ) - y_i) x_i with s the logistic function; stochastic gradient with a batch of P
#             indices drawn uniformly with replacement, grad U_hat(θ) = (n/P) sum_{i in B} grad ell_i(θ) + θ / sigma0^2

module Banknote
using LinearAlgebra, Random, Statistics
export Data, load_data, potential, potential_grad!, datum_grad!, stoch_grad!, hessian, map_estimate, FEATURES

const FEATURES = ["variance", "skewness", "curtosis", "entropy", "intercept"]

struct Data
    X::Matrix{Float64}      # n x 5, standardized inputs and a column of ones
    y::Vector{Float64}      # labels in {0, 1}
    sigma0sq::Float64
end

function load_data(path; sigma0sq=1.0)
    rows = [parse.(Float64, split(strip(l), ',')) for l in eachline(path) if !isempty(strip(l))]
    R = reduce(hcat, rows)'
    F = R[:, 1:4]
    X = hcat((F .- mean(F; dims=1)) ./ std(F; dims=1), ones(size(R, 1)))
    return Data(X, R[:, 5], sigma0sq)
end

logistic(t) = 1 / (1 + exp(-t))
softplus(t) = t > 0 ? t + log1p(exp(-t)) : log1p(exp(t))

"U(θ), with g = grad U(θ), with a work vector r of length n"
function potential_grad!(g, r, D::Data, θ)
    mul!(r, D.X, θ)
    L = 0.0
    @inbounds for i in eachindex(r)
        t = r[i]
        L += softplus(t) - D.y[i] * t
        r[i] = logistic(t) - D.y[i]
    end
    mul!(g, transpose(D.X), r)
    @inbounds for k in eachindex(g)
        g[k] += θ[k] / D.sigma0sq
    end
    return L + sum(abs2, θ) / (2D.sigma0sq)
end

potential(D::Data, θ) = potential_grad!(zeros(length(θ)), zeros(size(D.X, 1)), D, θ)

"g = grad ell_i(θ), the gradient of the i-th data term without the prior"
function datum_grad!(g, D::Data, θ, i)
    t = 0.0
    @inbounds for k in eachindex(θ)
        t += D.X[i, k] * θ[k]
    end
    c = logistic(t) - D.y[i]
    @inbounds for k in eachindex(θ)
        g[k] = c * D.X[i, k]
    end
    return g
end

"g = stochastic gradient with a batch of P indices drawn uniformly with replacement, with a work vector gi of length d"
function stoch_grad!(g, gi, D::Data, θ, P, rng)
    n = size(D.X, 1)
    g .= 0.0
    for _ in 1:P
        datum_grad!(gi, D, θ, rand(rng, 1:n))
        g .+= gi
    end
    c = n / P
    @inbounds for k in eachindex(g)
        g[k] = c * g[k] + θ[k] / D.sigma0sq
    end
    return g
end

"Hessian of U at θ"
function hessian(D::Data, θ)
    p = logistic.(D.X * θ)
    return Symmetric(D.X' * (D.X .* (p .* (1 .- p))) + I / D.sigma0sq)
end

"MAP estimate by Newton's method from 0, with step halving"
function map_estimate(D::Data; tol=1e-10, maxit=100)
    θ = zeros(size(D.X, 2))
    g, r = zeros(length(θ)), zeros(size(D.X, 1))
    U = potential_grad!(g, r, D, θ)
    for _ in 1:maxit
        norm(g) < tol && break
        δ = hessian(D, θ) \ g
        t = 1.0
        while true
            θn = θ .- t .* δ
            Un = potential(D, θn)
            if Un <= U || t < 1e-12
                θ = θn
                break
            end
            t /= 2
        end
        U = potential_grad!(g, r, D, θ)
    end
    return θ
end

end
