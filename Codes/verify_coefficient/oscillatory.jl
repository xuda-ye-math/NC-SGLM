# The integrals pi(phi_0'' U'') and pi(phi_0''' U''') of candidates.jl for the oscillatory potentials
# U(x) = x^2 + delta^alpha sin(x/delta), with U'' = 2 - delta^(alpha-2) sin(x/delta) and
# U''' = -delta^(alpha-3) cos(x/delta), so that U''' grows as delta -> 0 when alpha < 3, and U'' stays in [1, 3] for
# alpha >= 2 and delta <= 1.
#
#     julia --project=. oscillatory.jl
#
# Prints the table and writes it to oscillatory.md, with the check of candidates.jl (the forms after an integration by
# parts and the grid of half the spacing).

using Printf

include(joinpath(@__DIR__, "candidates.jl"))

function oscillation(delta, alpha)
    a = delta^alpha
    (name = @sprintf("%g | 1/%g", alpha, 1 / delta),
     U = x -> x^2 + a * sin(x / delta),
     d1 = x -> 2x + a / delta * cos(x / delta),
     d2 = x -> 2 - a / delta^2 * sin(x / delta),
     d3 = x -> -a / delta^3 * cos(x / delta),
     d4 = x -> a / delta^4 * sin(x / delta))
end

function scan()
    dx = 1e-4
    tests = filter(F -> F.name in ("cos(2x)", "cos(x)", "sin(x)"), TESTS)
    out = ["| alpha | delta | f | pi(f) | pi(phi0'' U'') | pi(phi0''' U''') | pi(phi0''' U''')/24 | check |",
           "|---|---|---|---|---|---|---|---|"]
    for alpha in (2.0, 2.5, 3.0), delta in (1, 1/2, 1/4, 1/8, 1/16, 1/32), F in tests
        P = oscillation(delta, alpha)
        r = integrals(P, F, dx)
        s = integrals(P, F, dx / 2)
        check = maximum(abs, (r.A2 - r.A2ibp, r.A3 - r.A3ibp, r.A2 - s.A2, r.A3 - s.A3))
        push!(out, @sprintf("| %s | %s | %.4f | %+.4f | %+.4f | %+.5f | %.1e |",
                            P.name, F.name, r.pif, r.A2, r.A3, r.A3 / 24, check))
    end
    text = join(out, "\n") * "\n\nU(x) = x^2 + delta^alpha sin(x/delta). check: largest difference between the integrals, " *
           "their forms after an integration by parts, and their values on the grid of half the spacing " *
           "(spacing $dx on [-10, 10]).\n"
    print(text)
    write(joinpath(@__DIR__, "oscillatory.md"), text)
end

scan()
