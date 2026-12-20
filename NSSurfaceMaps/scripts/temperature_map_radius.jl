# Does a *temperature* map (local blackbody, log T in Y_lm) remove the radius degeneracy
# that the linear emissivity map has?  (See radius_information.jl for the linear case.)
#
# Noise-free pulsed harmonics k = 1..K come from a log-T map at R_true.  The truth is
# "self-consistent": log T is band-limited at the fit's lmax, so the residual at R_true is
# zero.  At each trial R, the log-T map (and, in case B, an overall flux scale) is fitted
# by Levenberg–Marquardt with analytic Jacobians.  Each fit is warm-started from the truth
# and from the neighbouring R's solution, keeping the better one.
#
#   case A: absolute flux scale known (distance known, so absolute normalization)
#   case B: free overall flux scale (distance unknown)
#
# Run:  julia --project=NSSurfaceMaps NSSurfaceMaps/scripts/temperature_map_radius.jl

using NSSurfaceMaps
using LinearAlgebra
using Printf

const K = 3
const energies = collect(range(0.3, 2.0; length=14))
const R_true = 12.0
const Rs = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0]
const lmax = 4
const grid = (nθ=64, nϕ=256)
const stride = 8

spotA = cap_map(deg2rad(60), 0.0, deg2rad(20); edge=0.05)
spotB = cap_map(deg2rad(125), deg2rad(190), deg2rad(12); edge=0.05)
logT_truth(θ, φ) = log(0.05 + 0.20 * spotA(θ, φ) + 0.15 * spotB(θ, φ))

struct Problem
    kg::KernelGrid
    Ymat::Matrix{Float64}   # (nθ nϕ) × n_lm
    d::Vector{ComplexF64}   # data, k = 1..K stacked over energy
    dnorm::Float64
    free_scale::Bool
end

function model_and_jac(P::Problem, p)
    nlm = size(P.Ymat, 2)
    y = p[1:nlm]
    logA = P.free_scale ? p[end] : 0.0
    Tg = reshape(exp.(P.Ymat * y), length(P.kg.cosθ), length(P.kg.ϕ))
    F, dF = temperature_harmonics_jacobian(P.kg, Tg, energies, K; stride=stride)
    A = exp(logA)
    m = A .* vec(permutedims(F[2:end, :]))                 # (nE*K): energy fastest
    dFr = reshape(permutedims(dF[2:end, :, :, :], (2, 1, 3, 4)), length(m), :)  # (nE*K) × grid
    J = A .* (dFr * (vec(Tg) .* P.Ymat))                   # ∂m/∂y
    if P.free_scale
        J = hcat(J, m)
    end
    return m, J
end

realify(v) = vcat(real.(v), imag.(v))

function lm_fit(P::Problem, p0; maxiter=200)
    p = copy(p0)
    m, J = model_and_jac(P, p)
    r = realify(P.d .- m) ./ P.dnorm
    Jr = realify(J) ./ P.dnorm         # works column-wise: rows real then imag
    cost = sum(abs2, r)
    λ = 1e-3
    for it in 1:maxiter
        H = Jr' * Jr
        g = Jr' * r
        accepted = false
        for _ in 1:20
            δ = (H + λ * Diagonal(diag(H) .+ 1e-12)) \ g
            pn = p .+ δ
            mn, Jn = model_and_jac(P, pn)
            rn = realify(P.d .- mn) ./ P.dnorm
            cn = sum(abs2, rn)
            if cn < cost
                rel = (cost - cn) / max(cost, 1e-300)
                p, r, Jr, cost = pn, rn, realify(Jn) ./ P.dnorm, cn
                λ = max(λ / 3, 1e-12)
                accepted = true
                (rel < 1e-10 || cost < 1e-28) && return p, cost
                break
            else
                λ *= 4
            end
        end
        accepted || break
    end
    return p, cost
end

function main()
    println("Building kernels (M = 2.08, i = 87.5°, P = 2.886 ms; grid $(grid), $(length(kernel_grid(NSGeometry(); grid...).ϕ) ÷ stride) phases) …")
    kgs = Dict(R => kernel_grid(NSGeometry(R=R); grid...) for R in Rs)
    Y = ylm_grid(kgs[R_true], lmax)
    Ymat = reshape(Y, :, size(Y, 3))
    y_true = project_map(logT_truth, lmax)
    T_true = reshape(exp.(Ymat * y_true), grid.nθ, grid.nϕ)
    @printf("Truth log-T map: lmax = %d (%d coefficients); T range %.3f–%.3f keV\n",
            lmax, length(y_true), minimum(T_true), maximum(T_true))
    F_true = temperature_harmonics(kgs[R_true], T_true, energies, K; stride=stride)
    d = vec(permutedims(F_true[2:end, :]))
    @printf("|F_k| summed over energy, k = 1..%d: %s\n", K,
            join([@sprintf("%.3g", sum(abs, F_true[k+1, :])) for k in 1:K], ", "))

    # Jacobian check against finite differences at the truth.
    let P = Problem(kgs[11.0], Ymat, d, norm(d), true)
        p = vcat(y_true, 0.0)
        m, J = model_and_jac(P, p)
        h = 1e-6
        err = 0.0
        for j in (1, 7, length(p))
            pp = copy(p); pp[j] += h
            fd = (model_and_jac(P, pp)[1] .- m) ./ h
            err = max(err, norm(fd .- J[:, j]) / norm(J[:, j]))
        end
        @printf("Jacobian check (relative error vs finite differences): %.1e\n", err)
    end

    for free_scale in (false, true)
        label = free_scale ? "B: free flux scale (distance unknown)" : "A: flux scale known (distance known)"
        println("\nCase $label")
        println("   R [km]   resid/signal   iters-start   log(scale)   T_max [keV]")
        order = sortperm(abs.(Rs .- R_true))   # sweep outward from R_true
        sols = Dict{Float64,Vector{Float64}}()
        res = Dict{Float64,Tuple{Float64,String}}()
        p_true = free_scale ? vcat(y_true, 0.0) : copy(y_true)
        for i in order
            R = Rs[i]
            P = Problem(kgs[R], Ymat, d, norm(d), free_scale)
            starts = [("truth", p_true)]
            nb = [Rn for Rn in keys(sols) if abs(Rn - R) ≤ 0.51]
            for Rn in nb
                push!(starts, ("R=$(Rn)", sols[Rn]))
            end
            best = (Inf, p_true, "")
            for (nm, p0) in starts
                p, c = lm_fit(P, p0)
                c < best[1] && (best = (c, p, nm))
            end
            sols[R] = best[2]
            res[R] = (sqrt(best[1]), best[3])
        end
        for R in Rs
            p = sols[R]
            Tg = exp.(Ymat * p[1:length(y_true)])
            @printf("   %5.1f    %10.2e     %-10s   %8.3f     %.3f%s\n", R, res[R][1], res[R][2],
                    free_scale ? p[end] : 0.0, maximum(Tg), R == R_true ? "   <- R_true" : "")
        end
    end
end

main()
