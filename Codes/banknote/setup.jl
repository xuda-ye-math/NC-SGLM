# Scales of the posterior and of the gradient noise, for the choice of the step size h and the batch size P.
#
#   julia --project=. setup.jl   > results/setup.log
#
# Checks the gradient of U against central differences and the Hessian against differences of the gradient, then prints
# the MAP estimate, the eigenvalues of the Hessian of U at the MAP (the Laplace approximation N(MAP, H^{-1})), and the
# covariance C(θ) of the gradient noise at the MAP for P = 1 (it scales like 1/P): its trace, its largest eigenvalue and
# its generalized eigenvalues against H. Writes results/laplace.csv (MAP and Laplace standard deviations per coordinate)
# and results/laplace_cov.csv (H^{-1}).

include("model.jl")
using .Banknote
using LinearAlgebra, Statistics, Printf, DelimitedFiles

const OUT = joinpath(@__DIR__, "results")
D = load_data(joinpath(@__DIR__, "data", "data_banknote_authentication.txt"))
n, d = size(D.X)

θ = map_estimate(D)
g, r = zeros(d), zeros(n)
potential_grad!(g, r, D, θ)
e = 1e-6
fd = [(potential(D, θ .+ e .* (1:d .== k)) - potential(D, θ .- e .* (1:d .== k))) / (2e) for k in 1:d]
gradU(x) = (gx = zeros(d); potential_grad!(gx, r, D, x); gx)
Hfd = reduce(hcat, [(gradU(θ .+ e .* (1:d .== k)) .- gradU(θ .- e .* (1:d .== k))) ./ (2e) for k in 1:d])
H = hessian(D, θ)
gsum = sum(datum_grad!(zeros(d), D, θ, i) for i in 1:n) .+ θ ./ D.sigma0sq
println(@sprintf("checks at the MAP: |grad U| = %.1e, max |grad U - central difference| = %.1e, max |Hessian - difference of the gradient| / |Hessian| = %.1e, |sum_i grad ell_i + prior - grad U| = %.1e",
                 norm(g), maximum(abs.(g .- fd)), maximum(abs.(H .- Hfd)) / opnorm(H), norm(gsum .- g)))
λ = eigvals(H)
Σcov = inv(H)
println(@sprintf("n = %d, d = %d, prior N(0, %.1f I), %d labels 1", n, d, D.sigma0sq, Int(sum(D.y))))
println(@sprintf("U(MAP) = %.4f, accuracy of the MAP classifier %.4f", potential(D, θ),
                 mean((D.X * θ .> 0) .== (D.y .== 1))))
println(@sprintf("Hessian at the MAP: lambda_min = %.4f, lambda_max = %.4f, condition number = %.1f", λ[1], λ[end],
                 λ[end] / λ[1]))
println(@sprintf("Laplace standard deviations: min %.4f, max %.4f", sqrt(minimum(diag(Σcov))), sqrt(maximum(diag(Σcov)))))
for k in 1:d
    println(@sprintf("    %-20s MAP %+.4e, Laplace sd %.3e", FEATURES[k], θ[k], sqrt(Σcov[k, k])))
end

# covariance of the gradient noise at the MAP for P = 1: n^2 times the covariance over i of grad ell_i
G = reduce(hcat, [datum_grad!(zeros(d), D, θ, i) for i in 1:n])
Gc = G .- mean(G; dims=2)
C1 = n^2 .* (Gc * Gc') ./ n
println(@sprintf("gradient noise at the MAP: Tr C = %.4e, lambda_max(C) = %.4e for P = 1 (both scale like 1/P); lambda_max(C) / lambda_max(H) = %.1f",
                 tr(C1), eigmax(Symmetric(C1)), eigmax(Symmetric(C1)) / λ[end]))
println("generalized eigenvalues of C against H: ",
        join([@sprintf("%.1f", x) for x in reverse(eigvals(Symmetric(C1), Matrix(H)))], " "))
writedlm(joinpath(OUT, "laplace.csv"), hcat(θ, sqrt.(diag(Σcov))), ',')
writedlm(joinpath(OUT, "laplace_cov.csv"), Σcov, ',')
println("wrote results/laplace.csv and results/laplace_cov.csv")
