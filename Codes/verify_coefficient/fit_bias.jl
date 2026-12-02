# Weighted least-squares fit of the evaluated coefficient (pi_h(f) - pi(f))/h^2 = A + B h + C h^2 over the step sizes
# h = 2^(-k/2), k >= KMIN, of the figures of plot_bias.py, that is, from 2^-1 to 2^-4, with the weights 1/se^2 of the
# tables, for RC-SGLM at P = 4, 8, 16 under the uniform noise (rc_sglm_uniform.jl) and the nonuniform noise
# eta(x) = 1 + 0.5 cos(2x) (rc_sglm_nonuniform.jl), and for LM (lm_full.jl), which does not depend on the noise. The
# intercept A, the extrapolation to h = 0, is compared with the exact limit of the tables, K^LM + K^SG/P for RC-SGLM
# and K^LM for LM; its standard error is that of the weighted fit.
#
#     julia --project=. fit_bias.jl
#
# Prints the comparison and writes tables/fit_bias.csv with, for each table: the noise, P (0 for LM), A, its standard
# error, B, C, chi^2 per degree of freedom, the exact limit and (A - exact)/se(A).

using Printf, LinearAlgebra

const KMIN = 2
const TABLES = [
    ("uniform", 4, "rcsglm_bias_uniform_P4_sigma1.0_T2.0e+08_seed1.csv"),
    ("uniform", 8, "rcsglm_bias_uniform_P8_sigma1.0_T2.0e+08_seed1.csv"),
    ("uniform", 16, "rcsglm_bias_uniform_P16_sigma1.0_T2.0e+08_seed1.csv"),
    ("nonuniform_a0.5_b2", 4, "rcsglm_bias_nonuniform_a0.5_b2_P4_T2.0e+08_seed1.csv"),
    ("nonuniform_a0.5_b2", 8, "rcsglm_bias_nonuniform_a0.5_b2_P8_T2.0e+08_seed1.csv"),
    ("nonuniform_a0.5_b2", 16, "rcsglm_bias_nonuniform_a0.5_b2_P16_T2.0e+08_seed1.csv"),
    ("any", 0, "lm_bias_T2.0e+08_seed1.csv"),
]

function readtable(path)
    lines = readlines(path)
    header = split(lines[1], ",")
    [Dict(zip(header, split(l, ","))) for l in lines[2:end]]
end

function fit(path)
    rows = filter(r -> parse(Int, r["k"]) >= KMIN, readtable(path))
    num(key) = parse.(Float64, getindex.(rows, key))
    h, y, s = num("h"), num("bias_over_h2"), num("se_over_h2")
    exact = haskey(rows[1], "limit") ? num("limit")[1] : num("K_LM")[1]
    X = hcat(ones(length(h)), h, h .^ 2)
    M = X' * Diagonal(1 ./ s .^ 2) * X
    coef = M \ (X' * Diagonal(1 ./ s .^ 2) * y)
    seA = sqrt(inv(M)[1, 1])
    chi2 = sum(((y - X * coef) ./ s) .^ 2) / (length(h) - 3)
    (A = coef[1], seA = seA, B = coef[2], C = coef[3], chi2 = chi2, exact = exact, n = length(h))
end

function main()
    fits = [(noise, P, fit(joinpath(@__DIR__, "tables", name))) for (noise, P, name) in TABLES]
    out = joinpath(@__DIR__, "tables", "fit_bias.csv")
    open(out, "w") do io
        println(io, "noise,P,A,se_A,B,C,chi2_per_dof,exact,deviation_in_se")
        for (noise, P, f) in fits
            println(io, join((noise, P, f.A, f.seA, f.B, f.C, f.chi2, f.exact, (f.A - f.exact) / f.seA), ","))
        end
    end
    println("| noise | P | points | A +- 2 se | exact | (A - exact)/se | B | C | chi^2/dof |")
    println("|---|---|---|---|---|---|---|---|---|")
    for (noise, P, f) in fits
        @printf("| %s | %s | %d | %.4f +- %.4f | %.4f | %+.1f | %.4f | %.4f | %.2f |\n", noise, P == 0 ? "LM" : string(P),
                f.n, f.A, 2f.seA, f.exact, (f.A - f.exact) / f.seA, f.B, f.C, f.chi2)
    end
    println("written to ", out)
end

main()
