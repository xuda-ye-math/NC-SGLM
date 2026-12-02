# The product of the noise factor of RC-SGLM with a vector (NC-SGLM-Paper, Section 2.4),
#
#     S chi = (I_d - (h/2) Chat_P)_+^{1/2} chi,   Chat_P = A A',
#
# where A is the d x P matrix of the centered stochastic gradients of a batch divided by sqrt(P (P-1)), so that Chat_P
# is the batch approximation of C(x)/P. The batch is passed as the d x P matrix G whose columns are the stochastic
# gradients g(x; xi^(1)), ..., g(x; xi^(P)).
#
#     noise_factor_naive(G, chi, h)        eigendecomposition of the d x d matrix Chat_P, cost of order d^2 P + d^3
#     noise_factor_naive!(out, ws, G, chi, h)  the same computation without allocation, with the arrays of a
#                                          NaiveWorkspace(d, P) and LAPACK dsyevr; for long runs on many threads
#     noise_factor_loops!(out, ws, G, chi, h)  the computation of noise_factor_naive! with loops only: Chat_P formed
#                                          directly and its eigendecomposition by cyclic Jacobi rotations, with the
#                                          arrays of a LoopWorkspace(d); no BLAS or LAPACK call, so that the threads of a
#                                          long run in small dimension do not wait on each other
#     stable_factor_loops!(out, ws, G, chi, h)  the factor (I_d - (h/4) Chat_P)_+ chi of SC-SGLM, by the same
#                                          computation with the SC eigenvalues
#     inverse_factor_loops!(out, ws, G, chi, h)  the inverse form (I_d + (h/4) Chat_P)^{-1} chi of IC-SGLM, by the same
#                                          computation with the IC eigenvalues
#     noise_factor_lowrank(G, chi, h)      eigendecomposition of the P x P matrix A'A, cost of order d P^2 + P^3
#     noise_factor_grouped(G, chi, h, P0)  the low-rank computation with the P0 group means in place of the P gradients
#     noise_factor_grouped!(out, ws, G, chi, h)  the same computation without allocation, with the arrays of a
#                                          GroupedWorkspace(d, P0) and LAPACK dsyevr; for long runs
#     stable_factor_grouped!(out, ws, G, chi, h)  the grouped factor (I_d - (h/4) Chat_{P,P0})_+ chi of SC-SGLM, by
#                                          the computation of noise_factor_grouped! with the SC eigenvalues
#     linear_factor(G, chi, h)             the linear form (I_d - (h/4) Chat_P) chi of CC-SGLD, cost of order d P
#     linear_factor!(out, mu, G, chi, h)   the same computation without allocation, with a work vector mu of length d;
#                                          for long runs
#     inverse_factor(G, chi, h)            the inverse form (I_d + (h/4) Chat_P)^{-1} chi of IC-SGLM, by the Cholesky
#                                          factorization of the d x d matrix
#     inverse_factor_cg!(out, ws, G, chi, h, iters)  the same product by iters conjugate gradient iterations from 0,
#                                          without allocation, with the arrays of an InverseWorkspace(d, P); cost of
#                                          order d P per iteration; for long runs
#
# Not a package: include("noise_factor.jl") defines these functions in the including scope. Checks: noise_factor_test.jl.

using LinearAlgebra

"""
    centered_gradients(G)

The d x P matrix A with the columns (g(x; xi^(p)) - g_P(x)) / sqrt(P (P-1)), g_P(x) the mean of the columns of G, so
that A A' is the batch approximation Chat_P.
"""
function centered_gradients(G::AbstractMatrix)
    P = size(G, 2)
    P >= 2 || throw(ArgumentError("the batch approximation needs P >= 2, got P = $P"))
    return (G .- sum(G, dims = 2) ./ P) ./ sqrt(P * (P - 1))
end

"""
    group_means(G, P0)

The d x P0 matrix of the means of the P0 consecutive groups of P/P0 columns of G.
"""
function group_means(G::AbstractMatrix, P0::Integer)
    d, P = size(G)
    (P0 >= 2 && P % P0 == 0) || throw(ArgumentError("P0 must be at least 2 and divide P = $P, got P0 = $P0"))
    n = P ÷ P0
    return dropdims(sum(reshape(G, d, n, P0), dims = 2), dims = 2) ./ n
end

# eigenvalue lambda of Chat_P -> eigenvalue max(1 - h lambda/2, 0)^(1/2) of the noise factor
noise_eigenvalue(h, λ) = sqrt(max(1 - h * λ / 2, zero(λ)))

# (1 - max(1 - h lambda/2, 0)^(1/2)) / lambda, written without cancellation for small lambda
function lowrank_coefficient(h, λ)
    h * λ <= 2 && return (h / 2) / (1 + sqrt(1 - h * λ / 2))
    return 1 / λ
end

"""
    noise_factor_naive(G, chi, h)

S chi from the eigendecomposition of the d x d matrix Chat_P.
"""
function noise_factor_naive(G::AbstractMatrix, chi::AbstractVector, h::Real)
    A = centered_gradients(G)
    F = eigen(Symmetric(A * A'))
    return F.vectors * (noise_eigenvalue.(h, max.(F.values, 0)) .* (F.vectors' * chi))
end

"""
    NaiveWorkspace(d, P)

The arrays of noise_factor_naive! for batches of P stochastic gradients in dimension d: the centered gradients A, the
matrix Chat_P = A A', its eigenvalues lam (in increasing order) and eigenvectors V, and the workspace of LAPACK dsyevr,
whose size is queried once here.
"""
struct NaiveWorkspace
    A::Matrix{Float64}
    C::Matrix{Float64}
    lam::Vector{Float64}
    V::Matrix{Float64}
    u::Vector{Float64}
    isuppz::Vector{LinearAlgebra.BlasInt}
    work::Vector{Float64}
    iwork::Vector{LinearAlgebra.BlasInt}
    m::Base.RefValue{LinearAlgebra.BlasInt}
    info::Base.RefValue{LinearAlgebra.BlasInt}
end

function NaiveWorkspace(d::Integer, P::Integer)
    P >= 2 || throw(ArgumentError("the batch approximation needs P >= 2, got P = $P"))
    BlasInt = LinearAlgebra.BlasInt
    ws = NaiveWorkspace(zeros(d, P), zeros(d, d), zeros(d), zeros(d, d), zeros(d), zeros(BlasInt, 2d), zeros(1),
                        zeros(BlasInt, 1), Ref{BlasInt}(0), Ref{BlasInt}(0))
    dsyevr!(ws, BlasInt(-1), BlasInt(-1))
    resize!(ws.work, BlasInt(ws.work[1]))
    resize!(ws.iwork, ws.iwork[1])
    return ws
end

# eigenvalues ws.lam and eigenvectors ws.V of the symmetric matrix in the upper triangle of ws.C, which is overwritten,
# by LAPACK dsyevr with the arrays of ws; lwork = liwork = -1 is the workspace query
function dsyevr!(ws::NaiveWorkspace, lwork = length(ws.work), liwork = length(ws.iwork))
    n = size(ws.C, 1)
    ccall((LinearAlgebra.BLAS.@blasfunc(dsyevr_), LinearAlgebra.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{LinearAlgebra.BlasInt},
           Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ref{Float64}, Ref{Float64},
           Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{Float64}, Ptr{LinearAlgebra.BlasInt},
           Ptr{Float64}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt},
           Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt},
           Ptr{LinearAlgebra.BlasInt}, Clong, Clong, Clong),
          'V', 'A', 'U', n,
          ws.C, max(1, n), 0.0, 0.0,
          0, 0, -1.0, ws.m,
          ws.lam, ws.V, max(1, n), ws.isuppz,
          ws.work, lwork, ws.iwork, liwork,
          ws.info, 1, 1, 1)
    LinearAlgebra.LAPACK.chklapackerror(ws.info[])
    return ws
end

"""
    noise_factor_naive!(out, ws, G, chi, h)

S chi written to out, by the computation of noise_factor_naive with the arrays of the NaiveWorkspace ws, without
allocation. Afterwards ws.lam holds the eigenvalues of Chat_P in increasing order, so that the step is capped when
ws.lam[end] > 2/h.
"""
function noise_factor_naive!(out::AbstractVector, ws::NaiveWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real)
    d, P = size(G)
    A, lam, V, u = ws.A, ws.lam, ws.V, ws.u
    s = 1 / sqrt(P * (P - 1))
    @inbounds for i in 1:d
        mu = 0.0
        for p in 1:P
            mu += G[i, p]
        end
        mu /= P
        for p in 1:P
            A[i, p] = (G[i, p] - mu) * s
        end
    end
    BLAS.syrk!('U', 'N', 1.0, A, 0.0, ws.C)
    dsyevr!(ws)
    mul!(u, transpose(V), chi)
    @inbounds for i in 1:d
        u[i] *= noise_eigenvalue(h, max(lam[i], 0.0))
    end
    return mul!(out, V, u)
end

"""
    LoopWorkspace(d)

The arrays of noise_factor_loops!, stable_factor_loops! and inverse_factor_loops! in dimension d: the mean mu of the
batch, the matrix C = Chat_P, which the Jacobi rotations turn into the diagonal matrix of its eigenvalues, the
eigenvectors V and a vector u.
"""
struct LoopWorkspace
    mu::Vector{Float64}
    C::Matrix{Float64}
    V::Matrix{Float64}
    u::Vector{Float64}
end

LoopWorkspace(d::Integer) = LoopWorkspace(zeros(d), zeros(d, d), zeros(d, d), zeros(d))

# eigendecomposition C = V diag(C) V' of the symmetric matrix C in place by cyclic Jacobi rotations, until the
# off-diagonal entries carry at most 1e-30 of the squared Frobenius norm; loops only, without allocation
function jacobi_eigen!(C::AbstractMatrix, V::AbstractMatrix; maxsweep = 100)
    d = size(C, 1)
    @inbounds for j in 1:d, i in 1:d
        V[i, j] = i == j ? 1.0 : 0.0
    end
    for _ in 1:maxsweep
        off, tot = 0.0, 0.0
        @inbounds for j in 1:d, i in 1:d
            t = C[i, j]^2
            tot += t
            i != j && (off += t)
        end
        off <= 1e-30 * tot && return C, V
        @inbounds for p in 1:d - 1, q in p + 1:d
            apq = C[p, q]
            apq == 0 && continue
            τ = (C[q, q] - C[p, p]) / (2apq)
            t = (τ >= 0 ? 1.0 : -1.0) / (abs(τ) + sqrt(1 + τ^2))
            c = 1 / sqrt(1 + t^2)
            s = t * c
            for k in 1:d
                akp, akq = C[k, p], C[k, q]
                C[k, p] = c * akp - s * akq
                C[k, q] = s * akp + c * akq
            end
            for k in 1:d
                apk, aqk = C[p, k], C[q, k]
                C[p, k] = c * apk - s * aqk
                C[q, k] = s * apk + c * aqk
            end
            for k in 1:d
                vkp, vkq = V[k, p], V[k, q]
                V[k, p] = c * vkp - s * vkq
                V[k, q] = s * vkp + c * vkq
            end
        end
    end
    error("the Jacobi rotations did not converge in $maxsweep sweeps")
end

# out = V diag(f(lambda)) V' chi for the eigenvalues lambda and eigenvectors V of Chat_P of the batch G, with Chat_P
# formed directly and diagonalized by jacobi_eigen!; loops only, without allocation
function eigen_factor_loops!(out::AbstractVector, ws::LoopWorkspace, G::AbstractMatrix, chi::AbstractVector, f)
    d, P = size(G)
    mu, C, V, u = ws.mu, ws.C, ws.V, ws.u
    @inbounds for i in 1:d
        mu[i] = 0.0
    end
    @inbounds for p in 1:P, i in 1:d
        mu[i] += G[i, p]
    end
    @inbounds for i in 1:d
        mu[i] /= P
    end
    @inbounds for j in 1:d, i in 1:d
        C[i, j] = 0.0
    end
    @inbounds for p in 1:P, j in 1:d
        gj = G[j, p] - mu[j]
        for i in 1:j
            C[i, j] += (G[i, p] - mu[i]) * gj
        end
    end
    s2 = 1 / (P * (P - 1))
    @inbounds for j in 1:d, i in 1:j
        C[i, j] *= s2
        C[j, i] = C[i, j]
    end
    jacobi_eigen!(C, V)
    @inbounds for j in 1:d
        t = 0.0
        for i in 1:d
            t += V[i, j] * chi[i]
        end
        u[j] = t * f(C[j, j])
    end
    @inbounds for i in 1:d
        t = 0.0
        for j in 1:d
            t += V[i, j] * u[j]
        end
        out[i] = t
    end
    return out
end

"""
    noise_factor_loops!(out, ws, G, chi, h)

S chi of noise_factor_naive written to out, with the arrays of the LoopWorkspace ws, by loops only (Chat_P formed
directly, its eigendecomposition by cyclic Jacobi rotations), without allocation.
"""
noise_factor_loops!(out::AbstractVector, ws::LoopWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real) =
    eigen_factor_loops!(out, ws, G, chi, λ -> noise_eigenvalue(h, max(λ, 0.0)))

"""
    stable_factor_loops!(out, ws, G, chi, h)

The factor (I_d - (h/4) Chat_P)_+ of SC-SGLM times chi written to out: the eigenvalue lambda of Chat_P is replaced by
max(1 - h lambda/4, 0), by the computation of noise_factor_loops!.
"""
stable_factor_loops!(out::AbstractVector, ws::LoopWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real) =
    eigen_factor_loops!(out, ws, G, chi, λ -> max(1 - h * max(λ, 0.0) / 4, 0.0))

"""
    inverse_factor_loops!(out, ws, G, chi, h)

The inverse form (I_d + (h/4) Chat_P)^{-1} chi of IC-SGLM written to out: the eigenvalue lambda of Chat_P is replaced
by 1 / (1 + h lambda/4), by the computation of noise_factor_loops!.
"""
inverse_factor_loops!(out::AbstractVector, ws::LoopWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real) =
    eigen_factor_loops!(out, ws, G, chi, λ -> 1 / (1 + h * max(λ, 0.0) / 4))

"""
    noise_factor_lowrank(G, chi, h)

S chi from the eigendecomposition of the P x P matrix A'A = sum_i lambda_i v_i v_i', by (eq: low rank factor),
    S chi = chi - sum_i (1 - max(1 - h lambda_i/2, 0)^(1/2)) / lambda_i (v_i . A'chi) A v_i,
with A taken out of the sum over i. The eigenvalues lambda_i = 0 contribute nothing, since A v_i = 0.
"""
function noise_factor_lowrank(G::AbstractMatrix, chi::AbstractVector, h::Real)
    A = centered_gradients(G)
    F = eigen(Symmetric(A' * A))
    c = F.vectors * (lowrank_coefficient.(h, F.values) .* (F.vectors' * (A' * chi)))
    return chi - A * c
end

"""
    noise_factor_grouped(G, chi, h, P0)

The product with chi of the grouped noise factor, the noise factor with the batch approximation formed from the P0
group means of G, computed by noise_factor_lowrank.
"""
noise_factor_grouped(G::AbstractMatrix, chi::AbstractVector, h::Real, P0::Integer) =
    noise_factor_lowrank(group_means(G, P0), chi, h)

"""
    GroupedWorkspace(d, P0)

The arrays of noise_factor_grouped! in dimension d with P0 groups: eig, a NaiveWorkspace(P0, d) whose A holds the
transpose of the d x P0 matrix of the centered group means divided by sqrt(P0 (P0-1)), so that eig.C = A A' is the
P0 x P0 matrix of the low-rank computation, and a vector w of length P0.
"""
struct GroupedWorkspace
    eig::NaiveWorkspace
    w::Vector{Float64}
end

GroupedWorkspace(d::Integer, P0::Integer) = GroupedWorkspace(NaiveWorkspace(P0, d), zeros(P0))

"""
    noise_factor_grouped!(out, ws, G, chi, h)

The grouped noise factor times chi written to out, by the computation of noise_factor_grouped with P0 = the number of
groups of the GroupedWorkspace ws, without allocation. Afterwards ws.eig.lam holds the eigenvalues of the P0 x P0
matrix in increasing order, whose largest is the largest eigenvalue of Chat_{P,P0}, so that the step is capped when
ws.eig.lam[end] > 2/h.
"""
function noise_factor_grouped!(out::AbstractVector, ws::GroupedWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real)
    d, P = size(G)
    B, lam, V, u, w = ws.eig.A, ws.eig.lam, ws.eig.V, ws.eig.u, ws.w
    P0 = size(B, 1)
    (size(B, 2) == d && P % P0 == 0) || throw(ArgumentError("the workspace needs d = $(size(B, 2)) and P0 = $P0 dividing P, got d = $d, P = $P"))
    n = P ÷ P0
    s = 1 / sqrt(P0 * (P0 - 1))
    @inbounds for i in 1:d
        mu = 0.0
        for p in 1:P
            mu += G[i, p]
        end
        mu /= P
        for j in 1:P0
            t = 0.0
            for p in (j - 1) * n + 1:j * n
                t += G[i, p]
            end
            B[j, i] = (t / n - mu) * s
        end
    end
    BLAS.syrk!('U', 'N', 1.0, B, 0.0, ws.eig.C)
    dsyevr!(ws.eig)
    mul!(u, B, chi)
    mul!(w, transpose(V), u)
    @inbounds for i in 1:P0
        w[i] *= lowrank_coefficient(h, lam[i])
    end
    mul!(u, V, w)
    mul!(out, transpose(B), u)
    @inbounds for i in 1:d
        out[i] = chi[i] - out[i]
    end
    return out
end

# (1 - max(1 - h lambda/4, 0)) / lambda, the coefficient of the low-rank computation for the SC eigenvalue
stable_coefficient(h, λ) = h * λ <= 4 ? h / 4 : 1 / λ

"""
    stable_factor_grouped!(out, ws, G, chi, h)

The grouped factor of SC-SGLM times chi written to out: the eigenvalue lambda of Chat_{P,P0} is replaced by
max(1 - h lambda/4, 0), by the computation of noise_factor_grouped! with stable_coefficient in place of
lowrank_coefficient, without allocation. Afterwards ws.eig.lam holds the eigenvalues of the P0 x P0 matrix in increasing
order, the largest of which is the largest eigenvalue of Chat_{P,P0}.
"""
function stable_factor_grouped!(out::AbstractVector, ws::GroupedWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real)
    d, P = size(G)
    B, lam, V, u, w = ws.eig.A, ws.eig.lam, ws.eig.V, ws.eig.u, ws.w
    P0 = size(B, 1)
    (size(B, 2) == d && P % P0 == 0) || throw(ArgumentError("the workspace needs d = $(size(B, 2)) and P0 = $P0 dividing P, got d = $d, P = $P"))
    n = P ÷ P0
    s = 1 / sqrt(P0 * (P0 - 1))
    @inbounds for i in 1:d
        mu = 0.0
        for p in 1:P
            mu += G[i, p]
        end
        mu /= P
        for j in 1:P0
            t = 0.0
            for p in (j - 1) * n + 1:j * n
                t += G[i, p]
            end
            B[j, i] = (t / n - mu) * s
        end
    end
    BLAS.syrk!('U', 'N', 1.0, B, 0.0, ws.eig.C)
    dsyevr!(ws.eig)
    mul!(u, B, chi)
    mul!(w, transpose(V), u)
    @inbounds for i in 1:P0
        w[i] *= stable_coefficient(h, lam[i])
    end
    mul!(u, V, w)
    mul!(out, transpose(B), u)
    @inbounds for i in 1:d
        out[i] = chi[i] - out[i]
    end
    return out
end

"""
    linear_factor(G, chi, h)

The linear form (I_d - (h/4) Chat_P) chi of CC-SGLD.
"""
function linear_factor(G::AbstractMatrix, chi::AbstractVector, h::Real)
    A = centered_gradients(G)
    return chi - (h / 4) * (A * (A' * chi))
end

"""
    linear_factor!(out, mu, G, chi, h)

The linear form (I_d - (h/4) Chat_P) chi written to out, by the computation of linear_factor without allocation and
without BLAS: mu, a vector of length d, is overwritten by the mean of the columns of G, and each centered column
enters through its inner product with chi.
"""
function linear_factor!(out::AbstractVector, mu::AbstractVector, G::AbstractMatrix, chi::AbstractVector, h::Real)
    d, P = size(G)
    @inbounds for i in 1:d
        mu[i] = 0.0
        out[i] = chi[i]
    end
    @inbounds for p in 1:P, i in 1:d
        mu[i] += G[i, p]
    end
    @inbounds for i in 1:d
        mu[i] /= P
    end
    c = h / (4 * P * (P - 1))
    @inbounds for p in 1:P
        s = 0.0
        for i in 1:d
            s += (G[i, p] - mu[i]) * chi[i]
        end
        s *= c
        for i in 1:d
            out[i] -= s * (G[i, p] - mu[i])
        end
    end
    return out
end

"""
    inverse_factor(G, chi, h)

The inverse form (I_d + (h/4) Chat_P)^{-1} chi of IC-SGLM, by the Cholesky factorization of the d x d matrix.
"""
function inverse_factor(G::AbstractMatrix, chi::AbstractVector, h::Real)
    A = centered_gradients(G)
    return cholesky(Symmetric(I + (h / 4) * (A * A'))) \ chi
end

"""
    InverseWorkspace(d, P)

The arrays of inverse_factor_cg! in dimension d with batch size P: A, the d x P matrix of the centered stochastic
gradients divided by sqrt(P (P-1)), so that Chat_P = A A', the vectors r, p, q of length d of the conjugate gradient
iteration and a vector u of length P.
"""
struct InverseWorkspace
    A::Matrix{Float64}
    r::Vector{Float64}
    p::Vector{Float64}
    q::Vector{Float64}
    u::Vector{Float64}
end

InverseWorkspace(d::Integer, P::Integer) = InverseWorkspace(zeros(d, P), zeros(d), zeros(d), zeros(d), zeros(P))

"""
    inverse_factor_cg!(out, ws, G, chi, h, iters)

(I_d + (h/4) Chat_P)^{-1} chi approximated by iters iterations of the conjugate gradient method from 0, written to
out, without allocation and without BLAS, with the arrays of the InverseWorkspace ws; the matrix is applied as
v -> v + (h/4) A (A' v). Returns the relative residual |chi - (I_d + (h/4) Chat_P) out| / |chi| of the recursion.
"""
function inverse_factor_cg!(out::AbstractVector, ws::InverseWorkspace, G::AbstractMatrix, chi::AbstractVector, h::Real,
                            iters::Integer)
    d, P = size(G)
    A, r, p, q, u = ws.A, ws.r, ws.p, ws.q, ws.u
    c = h / 4
    s = 1 / sqrt(P * (P - 1))
    rr = 0.0
    @inbounds for i in 1:d
        mu = 0.0
        for j in 1:P
            mu += G[i, j]
        end
        mu /= P
        for j in 1:P
            A[i, j] = (G[i, j] - mu) * s
        end
        out[i] = 0.0
        r[i] = chi[i]
        p[i] = chi[i]
        rr += chi[i]^2
    end
    nb = sqrt(rr)
    for _ in 1:iters
        rr == 0 && break
        @inbounds for j in 1:P
            t = 0.0
            for i in 1:d
                t += A[i, j] * p[i]
            end
            u[j] = t
        end
        @inbounds for i in 1:d
            q[i] = 0.0
        end
        @inbounds for j in 1:P, i in 1:d
            q[i] += A[i, j] * u[j]
        end
        pq = 0.0
        @inbounds for i in 1:d
            q[i] = p[i] + c * q[i]
            pq += p[i] * q[i]
        end
        α = rr / pq
        rrn = 0.0
        @inbounds for i in 1:d
            out[i] += α * p[i]
            r[i] -= α * q[i]
            rrn += r[i]^2
        end
        β = rrn / rr
        @inbounds for i in 1:d
            p[i] = r[i] + β * p[i]
        end
        rr = rrn
    end
    return sqrt(rr) / nb
end
