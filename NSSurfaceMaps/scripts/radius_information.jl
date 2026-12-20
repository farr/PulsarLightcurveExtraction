# How much do the energy-resolved Fourier harmonics k = 1..K say about the radius?
#
# Make noise-free "data" from a two-spot map at R_true.  Then, for each trial R, fit the
# data with the best map (linear least squares, done analytically) and the best rest-frame
# blackbody temperature (profiled on a grid).  The leftover residual as a function of R
# shows what the harmonics can constrain.  A flat curve means R is in the null space.
#
# There are two truths:
#   * "self-consistent": the truth map is truncated at the fit's lmax, so any residual
#     away from R_true is pure information;
#   * "full spot": the truth map has lmax = 40, so truncation bias shows up as a
#     residual minimum displaced from R_true.
#
# Run:  julia --project=NSSurfaceMaps NSSurfaceMaps/scripts/radius_information.jl

using NSSurfaceMaps
using LinearAlgebra
using Printf

const K = 3                                   # highest Fourier order "measured"
const energies = collect(range(0.3, 2.0; length=18))
const R_true = 12.0
const kT_true = 0.25                          # rest-frame blackbody temperature (keV)
const beaming = thomson_beaming
const Rs = collect(10.0:0.5:15.0)
const kTs = collect(0.19:0.005:0.33)
const lmax_fits = (3, 4, 6, 10)
const lmax_true = 40
const grid = (nθ=128, nϕ=512)

spotA = cap_map(deg2rad(60), 0.0, deg2rad(20); edge=0.03)
spotB = cap_map(deg2rad(125), deg2rad(190), deg2rad(12); edge=0.03)
truth_map(θ, φ) = spotA(θ, φ) + 0.8 * spotB(θ, φ)

spec(kT) = Ep -> blackbody_energy(Ep, kT)

"""Fourier data d[k] (complex vectors over energy, k = 1..K) for map vector y."""
function harmonics(kg, y, lmax, kT)
    C = fourier_operator(kg, K, lmax, energies; spectrum=spec(kT), beaming=beaming)
    F = fourier_coefficients(C, y, lmax)
    return [F[k+1, :] for k in 1:K]
end

"""Least-squares residual norm² of data d against the operator at (kg, kT, lmax)."""
function residual2(kg, d, lmax, kT)
    C = fourier_operator(kg, K, lmax, energies; spectrum=spec(kT), beaming=beaming)
    r2 = 0.0
    for k in 1:K
        A = C[k+1]
        z = A \ d[k]
        r2 += sum(abs2, d[k] - A * z)
    end
    return r2
end

function profile_curve(d, lmax, kgs)
    norm2 = sum(sum(abs2, dk) for dk in d)
    out = Float64[]
    best_kT = Float64[]
    for (R, kg) in zip(Rs, kgs)
        r = [residual2(kg, d, lmax, kT) for kT in kTs]
        i = argmin(r)
        push!(out, sqrt(r[i] / norm2))
        push!(best_kT, kTs[i])
    end
    return out, best_kT
end

function main()
    println("Precomputing kernels for R = $(Rs) km (M = 2.08, i = 87.5°, P = 2.886 ms) …")
    kgs = [kernel_grid(NSGeometry(R=R); grid...) for R in Rs]
    kg_true = kgs[findfirst(==(R_true), Rs)]
    y_full = project_map(truth_map, lmax_true)

    d_full = harmonics(kg_true, y_full, lmax_true, kT_true)
    @printf("Truth: |F_k| summed over energy, k = 1..%d: %s\n", K,
            join([@sprintf("%.3g", sum(abs, dk)) for dk in d_full], ", "))

    for lmax in lmax_fits
        y_trunc = y_full[1:(lmax+1)^2]
        d_self = harmonics(kg_true, y_trunc, lmax, kT_true)
        self, kT_self = profile_curve(d_self, lmax, kgs)
        full, kT_full = profile_curve(d_full, lmax, kgs)
        println()
        println("lmax_fit = $lmax  (map parameters per order k: $(lmax - K + 1)–$lmax complex; data: $(length(energies)) complex per k)")
        println("   R [km]   resid/signal (self-consistent)  best kT   |  resid/signal (full spot)  best kT")
        for (i, R) in enumerate(Rs)
            @printf("   %5.1f      %10.2e                   %.3f   |     %10.2e            %.3f%s\n",
                    R, self[i], kT_self[i], full[i], kT_full[i], R == R_true ? "   <- R_true" : "")
        end
    end
end

main()
