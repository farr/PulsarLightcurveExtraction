# How much do the pulsed harmonics constrain R when the surface is two uniform circular
# spots (like the ST-U model of Riley+21 / Salmi+24), not a free map?
#
# Noise-free harmonics k = 1..K come from a two-spot star at R_true.  At each trial R,
# the spot parameters are refit by Levenberg–Marquardt (finite-difference Jacobian) from
# several starts: the truth, the neighbouring R's solution and random draws.  The best
# fit is kept.  Spot edges are logistic with width `edge` so that the fit is smooth on
# the grid.
#
#   emissivity: in-spot emissivities a1, a2 at one rest-frame kT.  The out-of-spot level
#               adds only to k = 0, so it drops out of the pulsed data.  The R information
#               here is purely from the spot-shape assumption.
#   temperature, distance known: hot spots T1, T2 on a surface at T_out, absolute flux
#               fixed.  This is closest to ST-U.
#   temperature, free scale: the same, with an extra overall flux scale.
#
# Run:  julia -t auto --project=NSSurfaceMaps NSSurfaceMaps/scripts/two_spot_radius.jl

using NSSurfaceMaps
using LinearAlgebra
using Printf
using Random

const K = 3
const energies = collect(range(0.3, 2.0; length=12))
const R_true = 12.0
const Rs = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0]
const grid = (nθ=64, nϕ=256)
const stride = 8
const edge = 0.04
const n_random = 6

# p = [θ1, φ1, log ρ1, log amp1, θ2, Δφ2, log ρ2, log amp2, log kT (emissivity) or log T_out (temperature), (log scale)]
const truth_emis = [deg2rad(60), 0.0, log(deg2rad(20)), log(1.0), deg2rad(125), deg2rad(190), log(deg2rad(12)), log(0.8), log(0.25)]
const truth_temp = [deg2rad(60), 0.0, log(deg2rad(20)), log(0.25), deg2rad(125), deg2rad(190), log(deg2rad(12)), log(0.20), log(0.05)]

function caps(kg, p)
    n = [(sqrt(1 - c^2) * cos(φ), sqrt(1 - c^2) * sin(φ), c) for c in kg.cosθ, φ in kg.ϕ]
    cap(θc, φc, ρ) = begin
        nc = (sin(θc) * cos(φc), sin(θc) * sin(φc), cos(θc))
        [1 / (1 + exp((acos(clamp(v[1] * nc[1] + v[2] * nc[2] + v[3] * nc[3], -1.0, 1.0)) - ρ) / edge)) for v in n]
    end
    c1 = cap(p[1], p[2], exp(p[3]))
    c2 = cap(p[5], p[2] + p[6], exp(p[7]))
    return c1, c2
end

function harmonics(kg, p, mode)
    c1, c2 = caps(kg, p)
    if mode === :emissivity
        I = exp(p[4]) .* c1 .+ exp(p[8]) .* c2
        T = fill(exp(p[9]), size(I))
        F = temperature_harmonics(kg, T, energies, K; stride=stride, intensity=I)
    else
        Tout = exp(p[9])
        T = Tout .+ (exp(p[4]) - Tout) .* c1 .+ (exp(p[8]) - Tout) .* c2
        F = temperature_harmonics(kg, T, energies, K; stride=stride)
        mode === :temp_free && (F = exp(p[10]) .* F)
    end
    return vec(permutedims(F[2:end, :]))
end

realify(v) = vcat(real.(v), imag.(v))

function lm_fit(kg, d, mode, p0; maxiter=120)
    dn = norm(d)
    resid(p) = realify(d .- harmonics(kg, p, mode)) ./ dn
    p = copy(p0)
    r = resid(p)
    cost = sum(abs2, r)
    λ = 1e-2
    for it in 1:maxiter
        J = zeros(length(r), length(p))
        for j in eachindex(p)
            h = 1e-5 * max(1.0, abs(p[j]))
            pp = copy(p); pp[j] += h
            J[:, j] = (r .- resid(pp)) ./ h   # = ∂model/∂p (residual = data - model)
        end
        H = J' * J
        g = J' * r
        accepted = false
        for _ in 1:15
            δ = (H + λ * Diagonal(diag(H) .+ 1e-12)) \ g
            pn = p .+ δ
            rn = resid(pn)
            cn = sum(abs2, rn)
            if isfinite(cn) && cn < cost
                rel = (cost - cn) / cost
                p, r, cost = pn, rn, cn
                λ = max(λ / 3, 1e-10)
                accepted = true
                (rel < 1e-9 || cost < 1e-26) && return p, cost
                break
            end
            λ *= 4
        end
        accepted || break
    end
    return p, cost
end

function random_start(rng, truth, mode)
    p = copy(truth)
    p[1] = acos(rand(rng) * 2 - 1); p[2] = 2π * rand(rng)
    p[5] = acos(rand(rng) * 2 - 1); p[6] = 2π * rand(rng)
    p[3] = log(deg2rad(8 + 25 * rand(rng))); p[7] = log(deg2rad(8 + 25 * rand(rng)))
    for j in (4, 8, 9)
        p[j] += 0.4 * randn(rng)
    end
    length(p) == 10 && (p[10] += 0.3 * randn(rng))
    return p
end

function run_case(mode, kgs)
    truth = mode === :emissivity ? truth_emis : (mode === :temp_free ? vcat(truth_temp, 0.0) : truth_temp)
    d = harmonics(kgs[R_true], truth, mode)
    sols = Dict{Float64,Vector{Float64}}()
    out = Dict{Float64,Tuple{Float64,String}}()
    for R in Rs[sortperm(abs.(Rs .- R_true))]
        starts = [("truth", truth)]
        for Rn in keys(sols)
            abs(Rn - R) ≤ 0.51 && push!(starts, ("R=$(Rn)", sols[Rn]))
        end
        rng = Xoshiro(round(Int, 100R))
        for i in 1:n_random
            push!(starts, ("rand$i", random_start(rng, truth, mode)))
        end
        results = Vector{Tuple{Float64,Vector{Float64},String}}(undef, length(starts))
        Threads.@threads for i in eachindex(starts)
            nm, p0 = starts[i]
            p, c = lm_fit(kgs[R], d, mode, p0)
            results[i] = (c, p, nm)
        end
        c, p, nm = results[argmin(first.(results))]
        sols[R] = p
        out[R] = (sqrt(c), nm)
    end
    return sols, out
end

function main()
    println("Threads: $(Threads.nthreads()); building kernels …")
    kgs = Dict(R => kernel_grid(NSGeometry(R=R); grid...) for R in Rs)
    for (mode, label) in ((:emissivity, "emissivity spots (one kT; out-of-spot level unobservable)"),
                          (:temp_known, "temperature spots, distance known"),
                          (:temp_free, "temperature spots, free flux scale"))
        t0 = time()
        sols, out = run_case(mode, kgs)
        @printf("\n%s   [%.0f s]\n", label, time() - t0)
        println("   R [km]   resid/signal   best start   θ1    ρ1    θ2    ρ2   (deg)   amp1/T1  amp2/T2  kT/Tout")
        for R in Rs
            p = sols[R]
            @printf("   %5.1f    %10.2e     %-9s  %5.1f %5.1f %5.1f %5.1f          %6.3f   %6.3f   %6.3f%s\n",
                    R, out[R][1], out[R][2], rad2deg(p[1]), rad2deg(exp(p[3])), rad2deg(p[5]), rad2deg(exp(p[7])),
                    exp(p[4]), exp(p[8]), exp(p[9]), R == R_true ? "   <- R_true" : "")
        end
    end
end

main()
