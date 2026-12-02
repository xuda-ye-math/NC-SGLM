# Candidate potentials U and test functions f in 1D for the experiment on the coefficient of h^2 in the numerical bias of
# RC-SGLM: for each pair, the integrals pi(phi_0'' U'') and pi(phi_0''' U''') with phi_0 the solution of the Poisson
# equation -L phi_0 = f - pi(f), L = d^2/dx^2 - U' d/dx, computed on a uniform grid by the trapezoidal rule.
#
#     julia --project=. candidates.jl
#
# In 1D, phi_0'(x) = -e^{U(x)} int_{-inf}^x (f - pi(f)) e^{-U}, phi_0'' = U' phi_0' - (f - pi(f)) and
# phi_0''' = U'' phi_0' + U' phi_0'' - f'. The integral is accumulated from the left up to the mode of e^{-U} and from
# the right beyond it, so that no cancellation occurs in the tails. As checks, the same integrals are computed in their
# forms after an integration by parts, pi(phi_0' (U' U'' - U''')) and pi(phi_0'' (U' U''' - U'''')), and on a grid of
# half the spacing. Prints the table and writes it to candidates.md.

using Printf

sech2(t) = 1 / cosh(t)^2

# U(x) = x^2/2 + a log cosh(b (x - s)), with U'' = 1 + a b^2 sech^2 in [1, 1 + a b^2]
function logcosh(a, b, s)
    t(x) = b * (x - s)
    (name = @sprintf("x^2/2 + %g logcosh(%g(x-%g))", a, b, s),
     U = x -> x^2 / 2 + a * log(cosh(t(x))),
     d1 = x -> x + a * b * tanh(t(x)),
     d2 = x -> 1 + a * b^2 * sech2(t(x)),
     d3 = x -> -2a * b^3 * sech2(t(x)) * tanh(t(x)),
     d4 = x -> -2a * b^4 * sech2(t(x)) * (sech2(t(x)) - 2tanh(t(x))^2))
end

# U(x) = x^2/2 + c e^{-x^2/2}, a double well for c > 1
function doublewell(c)
    g(x) = exp(-x^2 / 2)
    (name = @sprintf("x^2/2 + %g exp(-x^2/2)", c),
     U = x -> x^2 / 2 + c * g(x),
     d1 = x -> x - c * x * g(x),
     d2 = x -> 1 + c * (x^2 - 1) * g(x),
     d3 = x -> c * (3x - x^3) * g(x),
     d4 = x -> c * (x^4 - 6x^2 + 3) * g(x))
end

# U(x) = x^2/2 + a cos(b x), globally convex for a b^2 < 1
function cosine(a, b)
    (name = @sprintf("x^2/2 + %g cos(%g x)", a, b),
     U = x -> x^2 / 2 + a * cos(b * x),
     d1 = x -> x - a * b * sin(b * x),
     d2 = x -> 1 - a * b^2 * cos(b * x),
     d3 = x -> a * b^3 * sin(b * x),
     d4 = x -> a * b^4 * cos(b * x))
end

const POTENTIALS = [logcosh(1.0, 1.0, 0.0), logcosh(1.0, 2.0, 0.0), logcosh(1.0, 2.0, 1.0),
                    doublewell(1.5), doublewell(3.0), cosine(0.2, 2.0)]

const TESTS = [(name = "cos(x)", f = x -> cos(x), df = x -> -sin(x)),
               (name = "cos(2x)", f = x -> cos(2x), df = x -> -2sin(2x)),
               (name = "sin(x)", f = x -> sin(x), df = x -> cos(x)),
               (name = "sin(x)+cos(x)", f = x -> sin(x) + cos(x), df = x -> cos(x) - sin(x)),
               (name = "exp(-x^2/2)", f = x -> exp(-x^2 / 2), df = x -> -x * exp(-x^2 / 2)),
               (name = "exp(-(x-1)^2/2)", f = x -> exp(-(x - 1)^2 / 2), df = x -> -(x - 1) * exp(-(x - 1)^2 / 2)),
               (name = "tanh(x)", f = x -> tanh(x), df = x -> sech2(x))]

function integrals(P, F, dx; L = 10.0)
    x = collect(-L:dx:L)
    n = length(x)
    u = P.U.(x)
    w = exp.(-(u .- minimum(u)))
    trap(v) = dx * (sum(v) - (v[1] + v[end]) / 2)
    Z = trap(w)
    ev(v) = trap(v .* w) / Z
    fv = F.f.(x)
    pif = ev(fv)
    g = (fv .- pif) .* w
    left = zeros(n)
    for i in 2:n
        left[i] = left[i-1] + dx * (g[i-1] + g[i]) / 2
    end
    right = zeros(n)
    for i in n-1:-1:1
        right[i] = right[i+1] + dx * (g[i] + g[i+1]) / 2
    end
    m = argmax(w)
    G = [i <= m ? left[i] : -right[i] for i in 1:n]
    u1, u2, u3, u4 = P.d1.(x), P.d2.(x), P.d3.(x), P.d4.(x)
    p1 = -G ./ w
    p2 = u1 .* p1 .- (fv .- pif)
    p3 = u2 .* p1 .+ u1 .* p2 .- F.df.(x)
    (pif = pif, var = ev((fv .- pif) .^ 2),
     A2 = ev(p2 .* u2), A3 = ev(p3 .* u3),
     A2ibp = ev(p1 .* (u1 .* u2 .- u3)), A3ibp = ev(p2 .* (u1 .* u3 .- u4)))
end

function main()
    dx = 1e-4
    out = ["| U | f | pi(f) | Var(f) | pi(phi0'' U'') | pi(phi0''' U''') | pi(phi0''' U''')/24 | check |",
           "|---|---|---|---|---|---|---|---|"]
    for P in POTENTIALS, F in TESTS
        r = integrals(P, F, dx)
        s = integrals(P, F, dx / 2)
        check = maximum(abs, (r.A2 - r.A2ibp, r.A3 - r.A3ibp, r.A2 - s.A2, r.A3 - s.A3))
        push!(out, @sprintf("| %s | %s | %.4f | %.4f | %+.4f | %+.4f | %+.5f | %.1e |",
                            P.name, F.name, r.pif, r.var, r.A2, r.A3, r.A3 / 24, check))
    end
    text = join(out, "\n") * "\n\ncheck: largest difference between the integrals, their forms after an integration by " *
           "parts, and their values on the grid of half the spacing (spacing $dx on [-10, 10]).\n"
    print(text)
    write(joinpath(@__DIR__, "candidates.md"), text)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
