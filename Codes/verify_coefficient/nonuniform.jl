# The coefficient K^SG of Theorem 3 of NC-SGLM-Paper for the non-uniform Gaussian noise g(x; xi) = U'(x) + eta(x) xi
# with eta(x) = 1 + a cos(b x), so that C = eta^2, for U(x) = x^2/2 + 3 e^{-x^2/2} and f(x) = cos(2x):
#     K^SG = pi(phi_0'' (4 U' C' - 3 C'' + 2 C U''))/8 ,
# split into the part pi(phi_0'' C U'')/4, of the form of the uniform noise, and the part
# pi(phi_0'' (4 U' C' - 3 C''))/8 from the derivatives of C. Also printed: pi(C), the value pi(C) pi(phi_0'' U'')/4 of
# K^SG for the uniform noise of the same mean variance, K^LM = pi(phi_0''' U''')/24 and the limits K^LM + K^SG/P for
# P = 2, 4, 8, 16. The Poisson solution is computed as in candidates.jl. The check is the largest difference between
# K^SG, its form after an integration by parts, pi(phi_0' (U' w - w'))/8 with w = 4 U' C' - 3 C'' + 2 C U'', and its
# value on the grid of half the spacing.
#
#     julia --project=. nonuniform.jl [a,b ...]          e.g.  julia --project=. nonuniform.jl 0.5,2 0.5,1

using Printf

include(joinpath(@__DIR__, "candidates.jl"))

function coefficients(a, b, dx; L = 10.0)
    P = doublewell(3.0)
    F = TESTS[findfirst(F -> F.name == "cos(2x)", TESTS)]
    x = collect(-L:dx:L)
    n = length(x)
    u = P.U.(x)
    wt = exp.(-(u .- minimum(u)))
    trap(v) = dx * (sum(v) - (v[1] + v[end]) / 2)
    Z = trap(wt)
    ev(v) = trap(v .* wt) / Z
    fv = F.f.(x)
    pif = ev(fv)
    g = (fv .- pif) .* wt
    left = zeros(n)
    for i in 2:n
        left[i] = left[i-1] + dx * (g[i-1] + g[i]) / 2
    end
    right = zeros(n)
    for i in n-1:-1:1
        right[i] = right[i+1] + dx * (g[i] + g[i+1]) / 2
    end
    m = argmax(wt)
    G = [i <= m ? left[i] : -right[i] for i in 1:n]
    u1, u2, u3 = P.d1.(x), P.d2.(x), P.d3.(x)
    p1 = -G ./ wt
    p2 = u1 .* p1 .- (fv .- pif)
    p3 = u2 .* p1 .+ u1 .* p2 .- F.df.(x)
    eta = 1 .+ a .* cos.(b .* x)
    e1 = -a * b .* sin.(b .* x)
    e2 = -a * b^2 .* cos.(b .* x)
    e3 = a * b^3 .* sin.(b .* x)
    C = eta .^ 2
    C1 = 2 .* eta .* e1
    C2 = 2 .* (e1 .^ 2 .+ eta .* e2)
    C3 = 2 .* (3 .* e1 .* e2 .+ eta .* e3)
    w = 4 .* u1 .* C1 .- 3 .* C2 .+ 2 .* C .* u2
    w1 = 4 .* (u2 .* C1 .+ u1 .* C2) .- 3 .* C3 .+ 2 .* (C1 .* u2 .+ C .* u3)
    (klm = ev(p3 .* u3) / 24, ksg = ev(p2 .* w) / 8, ksg_ibp = ev(p1 .* (u1 .* w .- w1)) / 8,
     ksg_c = ev(p2 .* C .* u2) / 4, ksg_deriv = ev(p2 .* (4 .* u1 .* C1 .- 3 .* C2)) / 8,
     meanC = ev(C), uniform = ev(C) * ev(p2 .* u2) / 4)
end

function report(a, b)
    r = coefficients(a, b, 1e-4)
    s = coefficients(a, b, 5e-5)
    check = max(abs(r.ksg - r.ksg_ibp), abs(r.ksg - s.ksg))
    @printf("| %.2f | %.2f | %.4f | %+.5f | %+.5f | %+.5f | %+.5f | %+.5f | %s | %.1e |\n",
            a, b, r.meanC, r.ksg, r.ksg_c, r.ksg_deriv, r.uniform, r.klm,
            join((@sprintf("%.5f", r.klm + r.ksg / P) for P in (2, 4, 8, 16)), ", "), check)
end

function main()
    println("| a | b | pi(C) | K^SG | pi(phi0'' C U'')/4 | derivative part | uniform K^SG at sigma^2 = pi(C) | K^LM | limits P = 2, 4, 8, 16 | check |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for arg in (isempty(ARGS) ? ["0.5,2"] : ARGS)
        a, b = parse.(Float64, split(arg, ","))
        report(a, b)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
