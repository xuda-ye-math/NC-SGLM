# Checks of noise_factor.jl on random batches: the naive and the low-rank computations of S chi agree, also when
# max(1 - h lambda/2, 0) clips an eigenvalue, the grouped factor is the low-rank factor of the group means, the
# linear form is S chi up to the second order term in h, the computations without allocation agree with the others,
# and d conjugate gradient iterations give the inverse form.
#   julia noise_factor_test.jl

include(joinpath(@__DIR__, "noise_factor.jl"))
using LinearAlgebra, Random, Test

@testset "noise_factor.jl" begin
    rng = Xoshiro(1)
    for (d, P) in ((4, 2), (5, 8), (64, 16), (3, 12)), h in (1e-3, 0.5, 4.0)
        G = randn(rng, d, P) .* (1 .+ 3 .* rand(rng, P))'
        chi = randn(rng, d)
        @test noise_factor_lowrank(G, chi, h) ≈ noise_factor_naive(G, chi, h) rtol = 1e-10
        ws = NaiveWorkspace(d, P)
        out = zeros(d)
        @test noise_factor_naive!(out, ws, G, chi, h) ≈ noise_factor_naive(G, chi, h) rtol = 1e-10
        @test (@allocated noise_factor_naive!(out, ws, G, chi, h)) == 0
    end
    G = randn(rng, 6, 16)
    chi = randn(rng, 6)
    @test noise_factor_grouped(G, chi, 0.5, 4) ≈ noise_factor_lowrank(group_means(G, 4), chi, 0.5)
    @test group_means(G, 4)[:, 2] ≈ vec(sum(G[:, 5:8], dims = 2)) / 4
    for (d, P, P0) in ((6, 16, 4), (31, 128, 16), (3, 12, 6)), h in (1e-3, 0.5, 4.0)
        Gg = randn(rng, d, P) .* (1 .+ 3 .* rand(rng, P))'
        chig = randn(rng, d)
        wg = GroupedWorkspace(d, P0)
        outg = zeros(d)
        @test noise_factor_grouped!(outg, wg, Gg, chig, h) ≈ noise_factor_grouped(Gg, chig, h, P0) rtol = 1e-10
        Ag = centered_gradients(group_means(Gg, P0))
        @test wg.eig.lam[end] ≈ eigmax(Symmetric(Ag * Ag')) rtol = 1e-10
        @test (@allocated noise_factor_grouped!(outg, wg, Gg, chig, h)) == 0
    end
    A = centered_gradients(G)
    @test A * A' ≈ sum((G[:, p] - vec(sum(G, dims = 2)) / 16) * (G[:, p] - vec(sum(G, dims = 2)) / 16)' for p in 1:16) / (16 * 15)
    h = 1e-4
    @test norm(linear_factor(G, chi, h) - noise_factor_lowrank(G, chi, h)) <= 10 * h^2 * opnorm(A * A')^2 * norm(chi)
    for (d, P) in ((6, 16), (31, 128), (3, 2)), h in (1e-3, 0.5, 4.0)
        Gl = randn(rng, d, P) .* (1 .+ 3 .* rand(rng, P))'
        chil = randn(rng, d)
        outl, wl = zeros(d), zeros(d)
        @test linear_factor!(outl, wl, Gl, chil, h) ≈ linear_factor(Gl, chil, h) rtol = 1e-10
        @test (@allocated linear_factor!(outl, wl, Gl, chil, h)) == 0
    end
    for (d, P) in ((6, 16), (31, 128), (3, 2)), h in (1e-3, 0.5, 4.0)
        Gi = randn(rng, d, P) .* (1 .+ 3 .* rand(rng, P))'
        chii = randn(rng, d)
        Ai = centered_gradients(Gi)
        @test inverse_factor(Gi, chii, h) ≈ (I + (h / 4) * (Ai * Ai')) \ chii rtol = 1e-10
        wi, outi = InverseWorkspace(d, P), zeros(d)
        res = inverse_factor_cg!(outi, wi, Gi, chii, h, d)
        @test outi ≈ inverse_factor(Gi, chii, h) rtol = 1e-8
        @test res <= 1e-8
        @test (@allocated inverse_factor_cg!(outi, wi, Gi, chii, h, 6)) == 0
    end
end
