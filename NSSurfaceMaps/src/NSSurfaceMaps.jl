"""
    NSSurfaceMaps

Linear operators that take a neutron-star surface intensity map, expanded in real spherical
harmonics ``Y_{lm}``, to the energy-resolved Fourier coefficients of its pulse profile.
This is a "starry for neutron stars": the observed flux is linear in the map for fixed
geometry (mass, radius, inclination, spin period, local spectrum and beaming), so the
map can be marginalized analytically and only the geometry needs to be sampled.

Physics (Schwarzschild exterior, spherical star, as in Poutanen & Beloborodov 2006, PB06):

* exact light bending and light-travel delays from numerically integrated photon
  trajectories, including secondary images when ``R < 2 r_s`` (``u > 1/2``);
* Doppler boosting and aberration from the surface velocity ``v = 2πR sinθ / P``
  measured by a local static observer;
* gravitational redshift.

The specific (energy) flux from comoving area ``dS'`` is (PB06)

``dF_E = (1-u)^{1/2} δ^3 I'_{E'}(α') \\cos α \\, (d\\cos α/d\\cos ψ) \\, dS'/D^2``,

with ``E' = E / (δ \\sqrt{1-u})``, ``\\cos α' = δ \\cos α`` and ``dS' = γ R^2 dΩ``.  This
package returns *photon* flux ``dF_E / E`` per keV, with ``D = 1`` and ``R`` in km, so
absolute normalizations are arbitrary.

**Map convention.**  The comoving local intensity is
``I'(E', n, α') = m(n) \\, S(E') \\, b(\\cos α')``: a scalar surface map ``m(n)`` times a
*single* rest-frame spectrum ``S`` and beaming law ``b``.  Requiring one spectral shape
over the whole surface is what lets the energy dependence of the pulse constrain the
geometry: with a free map per energy, the map could absorb any harmonic content.

**Rotation and Fourier convention.**  The star rotates about ``+z`` (the spin axis), and
the observer lies in the ``x–z`` plane at inclination `inc` from ``+z``.  A point at body
longitude ``φ_b`` sits at azimuth ``ϕ = φ_b + 2πt`` relative to the observer at
rotational phase ``t``.  Complex Fourier coefficients are
``F_k = ∫_0^1 F(t) e^{-2πikt} dt``, and the fitting model's
``F(t) = Σ_k a_k \\cos 2πkt + b_k \\sin 2πkt`` has ``a_k = 2\\,\\mathrm{Re}\\,F_k`` and
``b_k = -2\\,\\mathrm{Im}\\,F_k``.  Because the integral over ``φ_b`` is analytic, Fourier
order ``k`` sees only ``m = ±k``.  For ``k ≥ 1``,

``F_k(E) = Σ_{l ≥ k} \\sqrt{π} \\, (y_{l,k} + i\\, y_{l,-k}) \\, ∫ d\\cos θ \\, \\bar P_l^k(\\cos θ) \\, H_k(θ, E)``,

where ``H_k`` is the azimuthal Fourier transform of the kernel, including the delay
phase.  An arbitrary phase zero is a rotation about ``z``, which multiplies
``y_{l,k} + i y_{l,-k}`` by ``e^{ikφ_0}``.  It is therefore absorbed into the map.
"""
module NSSurfaceMaps

using LinearAlgebra

export gauss_legendre, ylm_index, normalized_legendre, real_ylm, real_ylm_all
export NSGeometry, compactness, surface_beta
export BendingTable, bending_table, bend
export KernelGrid, kernel_grid, fourier_operator, fourier_coefficients, fit_convention
export project_map, cap_map, lightcurve_bruteforce
export ylm_grid, temperature_harmonics, temperature_harmonics_jacobian, dblackbody_dT
export blackbody_energy, isotropic_beaming, thomson_beaming

const GMSUN_OVER_C2_KM = 1.476625038  # G M_sun / c^2 [km]
const C_KM_S = 299_792.458             # [km/s]

# ----------------------------------------------------------------------------------------
# Quadrature and real spherical harmonics
# ----------------------------------------------------------------------------------------

"""
    gauss_legendre(n) -> (x, w)

Gauss–Legendre nodes and weights on ``[-1, 1]`` (Golub–Welsch).
"""
function gauss_legendre(n::Integer)
    β = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    return E.values, 2 .* E.vectors[1, :] .^ 2
end

"""
    ylm_index(l, m)

One-based position of ``(l, m)`` in a map vector ordered
``(0,0), (1,-1), (1,0), (1,1), (2,-2), …`` (starry's ordering).
"""
ylm_index(l, m) = l^2 + l + m + 1

"""
    normalized_legendre(lmax, x) -> P

Fully normalized associated Legendre functions ``P[l+1, m+1] = \\bar P_l^m(x)`` for
``0 ≤ m ≤ l ≤ lmax``, with ``∫_{-1}^{1} \\bar P_l^m(x)^2 dx = 1``.  No Condon–Shortley
phase is applied.
"""
function normalized_legendre(lmax::Integer, x::Real)
    T = float(typeof(x))
    P = zeros(T, lmax + 1, lmax + 1)
    s = sqrt(max(zero(T), 1 - x^2))
    P[1, 1] = 1 / sqrt(T(2))
    for m in 1:lmax
        P[m+1, m+1] = sqrt((2m + 1) / T(2m)) * s * P[m, m]
    end
    for m in 0:lmax-1
        P[m+2, m+1] = sqrt(T(2m + 3)) * x * P[m+1, m+1]
    end
    for m in 0:lmax, l in m+2:lmax
        a = sqrt((4l^2 - 1) / T(l^2 - m^2))
        b = sqrt(((l - 1)^2 - m^2) / T(4(l - 1)^2 - 1))
        P[l+1, m+1] = a * (x * P[l, m+1] - b * P[l-1, m+1])
    end
    return P
end

"""
    real_ylm(P, l, m, φ)

Real orthonormal spherical harmonic from a `normalized_legendre` table:
``\\bar P_l^0/\\sqrt{2π}`` for ``m = 0``, ``\\bar P_l^m \\cos(mφ)/\\sqrt{π}`` for ``m > 0`` and
``\\bar P_l^{|m|} \\sin(|m|φ)/\\sqrt{π}`` for ``m < 0``.
"""
function real_ylm(P, l, m, φ)
    m == 0 && return P[l+1, 1] / sqrt(2π)
    m > 0 && return P[l+1, m+1] * cos(m * φ) / sqrt(π)
    return P[l+1, -m+1] * sin(-m * φ) / sqrt(π)
end

"""
    real_ylm_all(lmax, θ, φ) -> Vector

All real ``Y_{lm}(θ, φ)`` up to `lmax`, in `ylm_index` order.
"""
function real_ylm_all(lmax, θ, φ)
    P = normalized_legendre(lmax, cos(θ))
    y = zeros((lmax + 1)^2)
    for l in 0:lmax, m in -l:l
        y[ylm_index(l, m)] = real_ylm(P, l, m, φ)
    end
    return y
end

# ----------------------------------------------------------------------------------------
# Geometry and exact light bending
# ----------------------------------------------------------------------------------------

"""
    NSGeometry(; M=2.08, R=12.0, P=2.8857e-3, inc=deg2rad(87.5))

Star mass `M` (solar masses), circumferential radius `R` (km), spin period `P` (s) and
inclination `inc` (radians, observer angle from the spin axis).  The defaults are
PSR J0740+6620's radio-timing mass, spin period and orbital inclination.
"""
Base.@kwdef struct NSGeometry
    M::Float64 = 2.08
    R::Float64 = 12.0
    P::Float64 = 2.8857e-3
    inc::Float64 = deg2rad(87.5)
end

"""Compactness ``u = r_s / R = 2GM/(Rc^2)``."""
compactness(g::NSGeometry) = 2 * GMSUN_OVER_C2_KM * g.M / g.R

"""Surface speed / c at colatitude `θ`, measured by a local static observer."""
surface_beta(g::NSGeometry, θ) = 2π * g.R * sin(θ) / (g.P * C_KM_S) / sqrt(1 - compactness(g))

"""
Tabulated exact Schwarzschild bending angle ``ψ(α)`` and light-travel delay
``Δt(α)`` (in units of ``R/c``, relative to a radial photon) for emission angles
``α ∈ [0, π/2]``.  See `bending_table`.
"""
struct BendingTable
    u::Float64
    α::Vector{Float64}
    ψ::Vector{Float64}
    dt::Vector{Float64}
    dψdα::Vector{Float64}
end

"""
    bending_table(u; nα=4001, nquad=256) -> BendingTable

Integrates the photon orbit from the surface to infinity.  The impact parameter is
``b = R \\sin α / \\sqrt{1-u}``.  With ``x = R/r``, the trajectory integrals are

``ψ = ∫_0^1 \\frac{q\\,dx}{\\sqrt{1 - q^2 x^2 (1 - u x)}}`` and
``\\frac{cΔt}{R} = ∫_0^1 \\frac{dx}{x^2 (1 - u x)}\\left[\\frac{1}{\\sqrt{1 - q^2 x^2(1-ux)}} - 1\\right]``,

where ``q = b/R``.  The substitution ``x = 1 - s^2`` removes the inverse-square-root
endpoint singularity at grazing emission.
"""
function bending_table(u::Real; nα::Integer=4001, nquad::Integer=256)
    0 ≤ u < 2/3 || throw(ArgumentError("need 0 ≤ u < 2/3 (star outside the photon sphere); got u = $u"))
    xs, ws = gauss_legendre(nquad)
    s = (xs .+ 1) ./ 2
    ws = ws ./ 2
    α = collect(range(0, π / 2; length=nα))
    ψ = similar(α)
    dt = similar(α)
    for (j, a) in enumerate(α)
        q = sin(a) / sqrt(1 - u)
        ψj = 0.0
        tj = 0.0
        for (si, wi) in zip(s, ws)
            x = 1 - si^2
            D = 1 - q^2 * x^2 * (1 - u * x)
            D = max(D, 0.0)
            jac = 2si
            ψj += wi * jac * q / sqrt(D)
            # The delay integrand is finite as x -> 0: [1/sqrt(D) - 1]/x^2 -> q^2/2.
            tj += wi * jac * (x < 1e-6 ? q^2 / 2 : (1 / sqrt(D) - 1) / x^2) / (1 - u * x)
        end
        ψ[j] = ψj
        dt[j] = tj
    end
    ψ[1] = 0.0
    dt[1] = 0.0
    dψdα = similar(α)
    for j in eachindex(α)
        jl, jr = max(j - 1, 1), min(j + 1, nα)
        dψdα[j] = (ψ[jr] - ψ[jl]) / (α[jr] - α[jl])
    end
    return BendingTable(float(u), α, ψ, dt, dψdα)
end

"""
    bend(tab, ψ) -> (α, dt, dψdα) or nothing

Emission angle, delay (in units of ``R/c``) and ``dψ/dα`` for a photon that bends by
`ψ` on its way to the observer.  Returns `nothing` if `ψ` exceeds the maximum bending
angle (grazing emission), i.e. that image is invisible.
"""
function bend(tab::BendingTable, ψ::Real)
    ψ > tab.ψ[end] && return nothing
    j = searchsortedlast(tab.ψ, ψ)
    j = clamp(j, 1, length(tab.ψ) - 1)
    f = (ψ - tab.ψ[j]) / (tab.ψ[j+1] - tab.ψ[j])
    lerp(v) = v[j] + f * (v[j+1] - v[j])
    return lerp(tab.α), lerp(tab.dt), lerp(tab.dψdα)
end

# ----------------------------------------------------------------------------------------
# Spectra and beaming
# ----------------------------------------------------------------------------------------

"""Rest-frame blackbody specific *energy* intensity (arbitrary normalization), `E`, `kT` in keV."""
blackbody_energy(E, kT) = E^3 / expm1(E / kT)

"""Isotropic beaming, ``b(μ) = 1``."""
isotropic_beaming(μ) = one(μ)

"""Electron-scattering (Thomson) atmosphere approximation ``b(μ) ∝ 0.42 + 0.86μ`` (Chandrasekhar)."""
thomson_beaming(μ) = (0.42 + 0.86μ) / 0.84

# ----------------------------------------------------------------------------------------
# Kernel on a (θ, ϕ) grid
# ----------------------------------------------------------------------------------------

"""
Energy-independent pieces of the flux kernel on a grid of colatitude ``θ``
(Gauss–Legendre in ``\\cos θ``) and observer-relative azimuth ``ϕ`` (uniform), summed over
primary and secondary images.  See `kernel_grid`.
"""
struct KernelGrid
    geom::NSGeometry
    cosθ::Vector{Float64}
    wθ::Vector{Float64}
    ϕ::Vector{Float64}
    # One entry per visible (θ, ϕ, image): indices and per-image quantities.
    iθ::Vector{Int}
    iϕ::Vector{Int}
    weight::Vector{Float64}   # (1-u)^{1/2} δ^3 cosα |dcosα/dcosψ| γ R^2
    redshift::Vector{Float64} # E_obs / E' = δ sqrt(1-u)
    cosα′::Vector{Float64}    # comoving emission angle cosine δ cosα
    delay::Vector{Float64}    # light-travel delay in rotational phase (cycles)
end

"""
    kernel_grid(g::NSGeometry; nθ=256, nϕ=1024, doppler=true, delays=true, bending=true)

Tabulate the geometry-dependent parts of the flux kernel.  The switches turn off
Doppler/aberration (`doppler=false` sets ``β = 0``), light-travel delays, or light
bending (`bending=false` uses straight rays, ``α = ψ``, but keeps the redshift).  Use
them to see which effect carries the information on `R`.
"""
function kernel_grid(g::NSGeometry; nθ::Integer=256, nϕ::Integer=1024, doppler::Bool=true,
                     delays::Bool=true, bending::Bool=true)
    u = compactness(g)
    tab = bending_table(bending ? u : 0.0)
    cosθ, wθ = gauss_legendre(nθ)
    ϕ = collect(range(0, 2π; length=nϕ + 1)[1:end-1])
    si, ci = sin(g.inc), cos(g.inc)
    delay_scale = g.R / C_KM_S / g.P   # (R/c)/P: delay in cycles per unit of R/c
    iθs, iϕs = Int[], Int[]
    W, Z, MU, DL = Float64[], Float64[], Float64[], Float64[]
    for (jθ, cθ) in enumerate(cosθ)
        sθ = sqrt(1 - cθ^2)
        β = doppler ? surface_beta(g, acos(cθ)) : 0.0
        γ = 1 / sqrt(1 - β^2)
        for (jϕ, ph) in enumerate(ϕ)
            cψ = clamp(ci * cθ + si * sθ * cos(ph), -1.0, 1.0)
            ψt = acos(cψ)
            for ψ in (ψt, 2π - ψt)        # primary and secondary image
                b = bend(tab, ψ)
                b === nothing && continue
                α, dt, dψdα = b
                cα, sα = cos(α), sin(α)
                cα ≤ 0 && continue
                sψ = sin(ψ)
                # |dcosα/dcosψ| = sinα / (sinψ dψ/dα); its limit at ψ -> 0 is 1/(dψ/dα)^2.
                jac = abs(sψ) < 1e-9 ? 1 / dψdα^2 : abs(sα / (sψ * dψdα))
                # Photon direction · rotation direction; sinψ < 0 for the secondary image
                # flips the tangent, as it should.
                cξ = abs(sψ) < 1e-9 ? 0.0 : -(sα / sψ) * si * sin(ph)
                δ = 1 / (γ * (1 - β * cξ))
                push!(iθs, jθ); push!(iϕs, jϕ)
                push!(W, sqrt(1 - u) * δ^3 * cα * jac * γ * g.R^2)
                push!(Z, δ * sqrt(1 - u))
                push!(MU, min(δ * cα, 1.0))
                push!(DL, delays ? dt * delay_scale : 0.0)
            end
        end
    end
    return KernelGrid(g, cosθ, wθ, ϕ, iθs, iϕs, W, Z, MU, DL)
end

"""
    fourier_kernels(kg, kmax, energies; spectrum, beaming) -> H

``H[k+1, jθ, iE] = (1/2π) ∫ dϕ \\, G(θ_j, ϕ, E) \\, e^{-ik(ϕ + 2π Δt/P)}``: the azimuthal
Fourier transform of the photon-flux kernel ``G = \\mathrm{weight} × S(E/z) b(μ′)/E``.
"""
function fourier_kernels(kg::KernelGrid, kmax::Integer, energies; spectrum, beaming=isotropic_beaming)
    nθ, nE = length(kg.cosθ), length(energies)
    H = zeros(ComplexF64, kmax + 1, nθ, nE)
    dϕ = 2π / length(kg.ϕ)
    for n in eachindex(kg.weight)
        jθ = kg.iθ[n]
        ph = kg.ϕ[kg.iϕ[n]] + 2π * kg.delay[n]
        bw = kg.weight[n] * beaming(kg.cosα′[n]) * dϕ / (2π)
        z = kg.redshift[n]
        e1 = cis(-ph)
        for (iE, E) in enumerate(energies)
            v = bw * spectrum(E / z) / E
            v == 0 && continue
            ek = complex(1.0)
            for k in 0:kmax
                H[k+1, jθ, iE] += v * ek
                ek *= e1
            end
        end
    end
    return H
end

"""
    fourier_operator(kg, kmax, lmax, energies; spectrum, beaming) -> Vector of matrices

`C[k+1]` is an `(nE, lmax - k + 1)` complex matrix with
``F_k(E) = Σ_{l=k}^{lmax} C[k+1][E, l-k+1] \\, z_{l,k}``.  Here
``z_{l,k} = y_{l,k} + i y_{l,-k}`` for ``k ≥ 1`` and ``z_{l,0} = y_{l,0}``.  See the module
docstring for conventions.
"""
function fourier_operator(kg::KernelGrid, kmax::Integer, lmax::Integer, energies; spectrum,
                          beaming=isotropic_beaming)
    kmax ≤ lmax || throw(ArgumentError("need kmax ≤ lmax"))
    H = fourier_kernels(kg, kmax, energies; spectrum, beaming)
    nθ, nE = length(kg.cosθ), length(energies)
    Ps = [normalized_legendre(lmax, x) for x in kg.cosθ]
    C = [zeros(ComplexF64, nE, lmax - k + 1) for k in 0:kmax]
    for k in 0:kmax
        az = k == 0 ? sqrt(2π) : sqrt(π)     # ∫ dφ_b Y_lm e^{ikφ_b} / \bar P_l^k
        for l in k:lmax, jθ in 1:nθ
            c = az * kg.wθ[jθ] * Ps[jθ][l+1, k+1]
            @views C[k+1][:, l-k+1] .+= c .* H[k+1, jθ, :]
        end
    end
    return C
end

"""
    fourier_coefficients(C, y, lmax) -> F

Apply `fourier_operator` output `C` to a real map vector `y` (`ylm_index` order, degree
up to at least `lmax`).  Returns `F[k+1, iE]`, the complex ``F_k(E)``.
"""
function fourier_coefficients(C, y::AbstractVector, lmax::Integer)
    kmax = length(C) - 1
    nE = size(C[1], 1)
    F = zeros(ComplexF64, kmax + 1, nE)
    for k in 0:kmax
        z = [k == 0 ? complex(y[ylm_index(l, 0)]) : complex(y[ylm_index(l, k)], y[ylm_index(l, -k)]) for l in k:lmax]
        F[k+1, :] = C[k+1] * z
    end
    return F
end

"""
    fit_convention(F) -> (a, b)

Convert complex ``F_k`` to the lightcurve model's ``a_k \\cos 2πkt + b_k \\sin 2πkt``
coefficients (rows ``k = 1…kmax``), i.e. ``a = 2\\,\\mathrm{Re}\\,F_k`` and
``b = -2\\,\\mathrm{Im}\\,F_k``.
"""
fit_convention(F) = (2 .* real.(F[2:end, :]), -2 .* imag.(F[2:end, :]))

# ----------------------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------------------

"""
    project_map(f, lmax; nθ=2lmax+8, nφ=4lmax+16) -> y

Project a surface function `f(θ, φ)` onto real ``Y_{lm}`` up to `lmax` by quadrature.
"""
function project_map(f, lmax::Integer; nθ::Integer=2lmax + 8, nφ::Integer=4lmax + 16)
    x, w = gauss_legendre(nθ)
    φs = range(0, 2π; length=nφ + 1)[1:end-1]
    y = zeros((lmax + 1)^2)
    for (xi, wi) in zip(x, w)
        P = normalized_legendre(lmax, xi)
        θ = acos(xi)
        for φ in φs
            fv = f(θ, φ) * wi * 2π / nφ
            fv == 0 && continue
            for l in 0:lmax, m in -l:l
                y[ylm_index(l, m)] += fv * real_ylm(P, l, m, φ)
            end
        end
    end
    return y
end

"""
    cap_map(θc, φc, ρ; edge=0.02) -> f(θ, φ)

A circular hot spot of angular radius `ρ` centred at `(θc, φc)`, with a logistic edge of
width `edge` (radians) so that its harmonic expansion converges.
"""
function cap_map(θc, φc, ρ; edge=0.02)
    nc = (sin(θc) * cos(φc), sin(θc) * sin(φc), cos(θc))
    return (θ, φ) -> begin
        c = clamp(nc[1] * sin(θ) * cos(φ) + nc[2] * sin(θ) * sin(φ) + nc[3] * cos(θ), -1.0, 1.0)
        1 / (1 + exp((acos(c) - ρ) / edge))
    end
end

"""
    lightcurve_bruteforce(kg, f, energies, kmax, nt; spectrum, beaming) -> F

Fourier coefficients ``F[k+1, iE]`` of the pulse from surface function `f(θ, φ_b)`,
computed directly: rotate the star through `nt` phases, sum the kernel over the surface,
and accumulate ``e^{-2πik t_{arr}}`` at each element's arrival phase (delays included).
Slow; meant only as an independent check of `fourier_operator`, which does the
longitude integral analytically through the ``Y_{lm}`` expansion.
"""
function lightcurve_bruteforce(kg::KernelGrid, f, energies, kmax::Integer, nt::Integer; spectrum,
                               beaming=isotropic_beaming)
    F = zeros(ComplexF64, kmax + 1, length(energies))
    dϕ = 2π / length(kg.ϕ)
    for t in (0:nt-1) ./ nt, n in eachindex(kg.weight)
        jθ = kg.iθ[n]
        φb = kg.ϕ[kg.iϕ[n]] - 2π * t
        fv = f(acos(kg.cosθ[jθ]), φb)
        fv == 0 && continue
        bw = fv * kg.wθ[jθ] * dϕ * kg.weight[n] * beaming(kg.cosα′[n]) / nt
        e1 = cis(-2π * (t + kg.delay[n]))
        for (iE, E) in enumerate(energies)
            v = bw * spectrum(E / kg.redshift[n]) / E
            ek = complex(1.0)
            for k in 0:kmax
                F[k+1, iE] += v * ek
                ek *= e1
            end
        end
    end
    return F
end

# ----------------------------------------------------------------------------------------
# Temperature maps (non-linear)
# ----------------------------------------------------------------------------------------

"""
    ylm_grid(kg, lmax) -> Y

Real ``Y_{lm}`` on the kernel grid's body-frame points: `Y[jθ, iφ, ylm_index(l, m)]`.
Body longitudes use the same uniform grid as the observer azimuth, ``φ_b = ϕ_i``.
"""
function ylm_grid(kg::KernelGrid, lmax::Integer)
    nθ, nϕ = length(kg.cosθ), length(kg.ϕ)
    Y = zeros(nθ, nϕ, (lmax + 1)^2)
    for (jθ, x) in enumerate(kg.cosθ)
        P = normalized_legendre(lmax, x)
        for (iφ, φ) in enumerate(kg.ϕ), l in 0:lmax, m in -l:l
            Y[jθ, iφ, ylm_index(l, m)] = real_ylm(P, l, m, φ)
        end
    end
    return Y
end

"""
    temperature_harmonics(kg, Tgrid, energies, kmax; beaming=isotropic_beaming, stride=4) -> F

Complex Fourier coefficients ``F[k+1, iE]`` of the photon-flux pulse for a surface whose
rest-frame emission is a blackbody of local temperature `Tgrid[jθ, iφ]` (keV), on the
grid of `ylm_grid`.  The model is non-linear in the map, so the longitude integral is done
numerically.  The star is rotated through `nϕ ÷ stride` phases, chosen so that body
longitudes stay on the grid, and ``e^{-2πik t_{arr}}`` is accumulated at each element's
arrival phase (delays included).

If `intensity` (a matrix on the same grid) is given, the local intensity is
`intensity[jθ, iφ] × B(T[jθ, iφ])`.  That covers emissivity maps at a uniform temperature
(pass a constant `Tgrid`) as well as two-level spot models.
"""
function temperature_harmonics(kg::KernelGrid, Tgrid::AbstractMatrix, energies, kmax::Integer;
                               beaming=isotropic_beaming, stride::Integer=4, intensity=nothing)
    nϕ = length(kg.ϕ)
    nϕ % stride == 0 || throw(ArgumentError("stride must divide nϕ"))
    nt = nϕ ÷ stride
    dϕ = 2π / nϕ
    nE = length(energies)
    T = promote_type(eltype(Tgrid), Float64)
    F = zeros(Complex{T}, kmax + 1, nE)
    bw = [kg.wθ[kg.iθ[n]] * dϕ * kg.weight[n] * beaming(kg.cosα′[n]) / nt for n in eachindex(kg.weight)]
    for s in 0:nt-1
        t = s / nt
        for n in eachindex(kg.weight)
            iφ = mod(kg.iϕ[n] - 1 - s * stride, nϕ) + 1
            kT = Tgrid[kg.iθ[n], iφ]
            a = intensity === nothing ? one(T) : intensity[kg.iθ[n], iφ]
            a == 0 && continue
            z = kg.redshift[n]
            e1 = cis(-2π * (t + kg.delay[n]))
            for (iE, E) in enumerate(energies)
                v = a * bw[n] * blackbody_energy(E / z, kT) / E
                ek = complex(one(T))
                for k in 0:kmax
                    F[k+1, iE] += v * ek
                    ek *= e1
                end
            end
        end
    end
    return F
end

"""Temperature derivative of `blackbody_energy(E, kT)`."""
function dblackbody_dT(E, kT)
    # E^3 (x/kT) e^x/(e^x - 1)^2, written as e^{-x}/(1 - e^{-x})^2 so it stays finite
    # (-> 0) deep in the Wien tail instead of becoming Inf/Inf.
    x = E / kT
    return E^3 * x / kT * exp(-x) / expm1(-x)^2
end

"""
    temperature_harmonics_jacobian(kg, Tgrid, energies, kmax; beaming, stride) -> (F, dF)

Like `temperature_harmonics`, but also returns `dF[k+1, iE, jθ, iφ] = ∂F_k(E)/∂T[jθ, iφ]`.
Chain this with `ylm_grid` to get derivatives with respect to map coefficients.
"""
function temperature_harmonics_jacobian(kg::KernelGrid, Tgrid::AbstractMatrix, energies, kmax::Integer;
                                        beaming=isotropic_beaming, stride::Integer=4)
    nθ, nϕ = size(Tgrid)
    nϕ == length(kg.ϕ) || throw(ArgumentError("Tgrid must be on the kernel grid"))
    nϕ % stride == 0 || throw(ArgumentError("stride must divide nϕ"))
    nt = nϕ ÷ stride
    dϕ = 2π / nϕ
    nE = length(energies)
    F = zeros(ComplexF64, kmax + 1, nE)
    dF = zeros(ComplexF64, kmax + 1, nE, nθ, nϕ)
    for s in 0:nt-1
        t = s / nt
        for n in eachindex(kg.weight)
            jθ = kg.iθ[n]
            iφ = mod(kg.iϕ[n] - 1 - s * stride, nϕ) + 1
            kT = Tgrid[jθ, iφ]
            z = kg.redshift[n]
            bw = kg.wθ[jθ] * dϕ * kg.weight[n] * beaming(kg.cosα′[n]) / nt
            e1 = cis(-2π * (t + kg.delay[n]))
            for (iE, E) in enumerate(energies)
                Ep = E / z
                v = bw * blackbody_energy(Ep, kT) / E
                dv = bw * dblackbody_dT(Ep, kT) / E
                ek = complex(1.0)
                for k in 0:kmax
                    F[k+1, iE] += v * ek
                    dF[k+1, iE, jθ, iφ] += dv * ek
                    ek *= e1
                end
            end
        end
    end
    return F, dF
end

end # module
