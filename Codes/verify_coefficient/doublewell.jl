# The integrals of candidates.jl and the coefficients K^LM = pi(phi_0''' U''')/24 and, for the uniform noise
# C = sigma^2, K^SG/sigma^2 = pi(phi_0'' U'')/4, for the double well U(x) = x^2/2 + c e^{-x^2/2} and f(x) = cos(2x),
# with the check of candidates.jl (the forms after an integration by parts and the grid of half the spacing).
#
#     julia --project=. doublewell.jl 8 [3 ...]

using Printf

include(joinpath(@__DIR__, "candidates.jl"))

function report(c)
    P = doublewell(c)
    F = TESTS[findfirst(F -> F.name == "cos(2x)", TESTS)]
    dx = 1e-4
    r = integrals(P, F, dx)
    s = integrals(P, F, dx / 2)
    check = maximum(abs, (r.A2 - r.A2ibp, r.A3 - r.A3ibp, r.A2 - s.A2, r.A3 - s.A3))
    @printf("U = %s, f = cos(2x): pi(f) = %.4f, Var(f) = %.4f, pi(phi0'' U'') = %+.4f, pi(phi0''' U''') = %+.4f, \
            K^LM = %+.5f, K^SG/sigma^2 = %+.5f, check %.1e\n",
            P.name, r.pif, r.var, r.A2, r.A3, r.A3 / 24, r.A2 / 4, check)
end

foreach(c -> report(parse(Float64, c)), isempty(ARGS) ? ["8"] : ARGS)
