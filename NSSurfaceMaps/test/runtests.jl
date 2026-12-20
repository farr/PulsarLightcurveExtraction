using NSSurfaceMaps
using LinearAlgebra
using Test

@testset "NSSurfaceMaps" begin
    @testset "Gauss–Legendre" begin
        x, w = gauss_legendre(10)
        @test sum(w) ≈ 2
        @test sum(w .* x .^ 18) ≈ 2 / 19
    end

    @testset "real Y_lm orthonormal" begin
        lmax = 6
        for (l, m) in ((0, 0), (2, -1), (3, 3), (5, -4), (6, 0))
            y = project_map((θ, φ) -> real_ylm_all(lmax, θ, φ)[ylm_index(l, m)], lmax)
            e = zeros((lmax + 1)^2)
            e[ylm_index(l, m)] = 1
            @test y ≈ e atol = 1e-10
        end
    end

    @testset "bending table" begin
        # Flat space: ψ = α and cΔt/R = 1 - cos α.
        t0 = bending_table(0.0)
        @test maximum(abs.(t0.ψ .- t0.α)) < 1e-8
        @test maximum(abs.(t0.dt .- (1 .- cos.(t0.α)))) < 1e-6
        # Beloborodov (2002): 1 - cos α ≈ (1 - cos ψ)(1 - u), accurate to ~1% at u = 0.3.
        u = 0.3
        t = bending_table(u)
        for α in (0.3, 0.8, 1.2)
            j = searchsortedfirst(t.α, α)
            @test isapprox(1 - cos(t.α[j]), (1 - cos(t.ψ[j])) * (1 - u); rtol=0.02)
            # `bend` inverts the table.
            @test bend(t, t.ψ[j])[1] ≈ t.α[j]
        end
        # Exact Schwarzschild: the whole star becomes visible (maximum bending exceeds π)
        # at R ≈ 1.76 r_s, u ≈ 0.568 (Pechenick+83).  Beloborodov's formula puts it at u = 1/2.
        @test bending_table(0.575).ψ[end] > π
        @test bending_table(0.560).ψ[end] < π
    end

    @testset "static uniform isotropic star" begin
        # Spectrum S(E') = E'^3 makes the photon flux E^2/(1-u) per unit cosα|dcosα/dcosψ|dS.
        # Summed over all images that integrates to πR^2, for any compactness.
        for M in (1.4, 2.45)   # u ≈ 0.34 and u ≈ 0.60 (with secondary images) at R = 12
            g = NSGeometry(M=M, R=12.0, P=1.0e3)   # very slow rotation
            u = compactness(g)
            kg = kernel_grid(g; nθ=256, nϕ=2048, doppler=false, delays=false)
            E = [1.0, 2.0]
            C = fourier_operator(kg, 2, 2, E; spectrum=Ep -> Ep^3)
            y = zeros(9)
            y[1] = sqrt(4π)   # m(n) = 1
            F = fourier_coefficients(C, y, 2)
            @test real.(F[1, :]) ≈ π * 12.0^2 .* E .^ 2 ./ (1 - u) rtol = 5e-3
            @test maximum(abs.(F[2:end, :])) < 1e-8 * abs(F[1, 1])
        end
    end

    @testset "operator matches brute-force rotation" begin
        g = NSGeometry(R=12.5)   # J0740 defaults: u ≈ 0.49, β ≈ 0.12 at the equator
        kg = kernel_grid(g; nθ=128, nϕ=512)
        E = [0.4, 1.0, 2.0]
        spec = Ep -> blackbody_energy(Ep, 0.25)
        f = cap_map(deg2rad(70), deg2rad(40), deg2rad(25); edge=0.08)
        lmax, kmax = 40, 3
        y = project_map(f, lmax)
        C = fourier_operator(kg, kmax, lmax, E; spectrum=spec, beaming=thomson_beaming)
        Fop = fourier_coefficients(C, y, lmax)
        Fbf = lightcurve_bruteforce(kg, f, E, kmax, 128; spectrum=spec, beaming=thomson_beaming)
        for k in 0:kmax
            @test Fop[k+1, :] ≈ Fbf[k+1, :] rtol = 2e-3
        end
        # Fit-convention coefficients reconstruct the pulse.
        a, b = fit_convention(Fop)
        t = 0.37
        Ft = real(Fop[1, 2]) + sum(a[k, 2] * cos(2π * k * t) + b[k, 2] * sin(2π * k * t) for k in 1:kmax)
        @test Ft ≈ real(sum(Fop[k+1, 2] * cis(2π * k * t) * (k == 0 ? 1 : 2) for k in 0:kmax))
    end

    @testset "temperature map: uniform-T limit and linear cross-check" begin
        g = NSGeometry(R=12.5)
        kg = kernel_grid(g; nθ=32, nϕ=128)
        E = [0.5, 1.0, 1.8]
        f = cap_map(deg2rad(70), deg2rad(40), deg2rad(30); edge=0.1)
        Tfun(θ, φ) = 0.1 + 0.15 * f(θ, φ)
        Tgrid = [Tfun(acos(c), φ) for c in kg.cosθ, φ in kg.ϕ]
        Ft = temperature_harmonics(kg, Tgrid, E, 3; stride=1)
        # Direct check: the same sum written out with the map evaluated at each rotated
        # body longitude, which checks the on-grid index shift in temperature_harmonics.
        Fd = zeros(ComplexF64, 4, length(E))
        nt = length(kg.ϕ)
        for t in (0:nt-1) ./ nt, n in eachindex(kg.weight)
            θ = acos(kg.cosθ[kg.iθ[n]]); φb = kg.ϕ[kg.iϕ[n]] - 2π * t
            w = kg.wθ[kg.iθ[n]] * (2π / length(kg.ϕ)) * kg.weight[n] / nt
            for (iE, e) in enumerate(E), k in 0:3
                Fd[k+1, iE] += w * blackbody_energy(e / kg.redshift[n], Tfun(θ, φb)) / e * cis(-2π * k * (t + kg.delay[n]))
            end
        end
        @test Ft ≈ Fd rtol = 1e-8
        # Uniform temperature: no pulsation, and k = 0 equals the linear operator's.
        Tu = fill(0.2, size(Tgrid))
        Fu = temperature_harmonics(kg, Tu, E, 2)
        C = fourier_operator(kg, 2, 2, E; spectrum=Ep -> blackbody_energy(Ep, 0.2))
        y = zeros(9); y[1] = sqrt(4π)
        @test Fu[1, :] ≈ fourier_coefficients(C, y, 2)[1, :] rtol = 1e-6
        @test maximum(abs.(Fu[2:end, :])) < 1e-6 * abs(Fu[1, 1])
    end
end
