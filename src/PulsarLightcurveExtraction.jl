module PulsarLightcurveExtraction

using AdvancedHMC
using ArviZ
using Bijectors
using BSplineKit
using Colors
using DimensionalData
using Distributions
using LinearAlgebra
using Makie
using PDMats
using ProgressLogging
using Statistics
using StatsBase
using StatsFuns
using Tullio
using Turing

export logdiffexp
export PI_TO_KEV
export cos_sin_matrices
export construct_bspline_basis, detector_fwhm, resolution_floor_knots
export construct_spline_spectral_bases
export segment_indices
export background_estimate
export segment_fisher_estimate
export spectral_design_matrices
export foreground_background_exposure
export phase_histogram_rates
export spec_fourier_model
export event_major
export rate_loglike
export husl_wheel
export traceplot
export median_and_bands
export foreground_background_lightcurves_segment
export single_segment_bg_only_model
export segment_bg_mle_and_information
export bg_loglike_grad_hess, bg_regularized_mode, segment_bg_linearization
export NUTSCustomBuffer

raw"""
    softplus(x[, eps=1.0])

Returns the softplus of `x/eps`, defined as `eps*log(1 + exp(x/eps))`, but
computed in a numerically-stable way.  The `eps` parameter controls the
"softness" of the function; as `eps` approaches zero, the softplus approaches
the ReLU function `max(0, x)`.
"""
function softplus(x)
    softplus(x, one(x))
end

function softplus(x, eps)
    eps * log1p(exp(-abs(x/eps))) + max(x, zero(x))
end

raw"""
    logdiffexp(x, y)

Returns ``\log\left( \exp(x) - \exp(y) \right)`` but computed in a
numerically-stable way.
"""
function logdiffexp(x, y)
    x + log1p(-exp(y-x))
end

""" 
    PI_TO_KEV

Conversion factor from PI channel to keV.
"""
const PI_TO_KEV = 0.01

""" 
    cos_sin_matrices(phases, n_fourier)

Given a vector of phases and number of Fourier harmonics, return design matrices
of cosine and sine terms for use in Fourier series modeling.
"""
function cos_sin_matrices(phases, n_fourier)
    cos_matrix = hcat([cos.(2*pi.*phases.*k) for k in 1:n_fourier]...)
    sin_matrix = hcat([sin.(2*pi.*phases.*k) for k in 1:n_fourier]...)
    return (cos_matrix, sin_matrix)
end

"""
    construct_bspline_basis(e_min, e_max, n_spec, spec_order; knots=nothing)

Returns the B-spline basis object with the given energy limits, number of basis
elements, and order.  By default the knots are placed logarithmically in energy;
pass `knots` (e.g. from [`resolution_floor_knots`](@ref)) to use explicit
breakpoints instead (they must run from `e_min` to `e_max`, and there must be
`n_spec - spec_order + 2` of them).
"""
function construct_bspline_basis(e_min, e_max, n_spec, spec_order; knots=nothing)
    n_knots = n_spec - spec_order + 2
    if knots === nothing
        knots = exp.(range(log(e_min), log(e_max), length=n_knots))
    else
        @assert length(knots) == n_knots "Need $(n_knots) knots for $(n_spec) order-$(spec_order) B-splines; got $(length(knots))."
        @assert first(knots) ≈ e_min && last(knots) ≈ e_max && issorted(knots) "Knots must increase from e_min to e_max."
    end
    # Copy: BSplineBasis pads the knot vector (repeated end knots) in place.
    return BSplineBasis(BSplineOrder(spec_order), collect(Float64, knots))
end

"""
    detector_fwhm(e_low, e_high, rmf_response; e_fit=(0.12, 3.6))

Fit the detector energy resolution as a function of energy from the RMF: the FWHM
(in keV) of the redistribution profile of each input-energy bin is measured from
the time-averaged RMF (rows are PI channels, `PI_TO_KEV` wide) and
`FWHM(E)^2 = a + b E` (noise plus Fano-like term) is fit over `e_fit`.  Returns
a function `E -> FWHM(E)`.
"""
function detector_fwhm(e_low, e_high, rmf_response; e_fit=(0.12, 3.6))
    egs = 0.5 .* (e_low .+ e_high)
    rmf_mean = ndims(rmf_response) == 3 ? dropdims(sum(rmf_response, dims=3), dims=3) ./ size(rmf_response, 3) : rmf_response
    function fwhm(col)
        m, i = findmax(col); h = m / 2
        l = i; while l > 1 && col[l-1] > h; l -= 1; end
        r = i; while r < length(col) && col[r+1] > h; r += 1; end
        lo = l > 1 ? (l - 1) + (h - col[l-1]) / (col[l] - col[l-1]) : l   # linearly interpolated half-max crossings
        hi = r < length(col) ? r + (col[r] - h) / (col[r] - col[r+1]) : r
        return PI_TO_KEV * (hi - lo)
    end
    sel = findall(e -> e_fit[1] <= e <= e_fit[2], egs)
    w = [fwhm(rmf_mean[:, i]) for i in sel]
    ab = hcat(ones(length(sel)), egs[sel]) \ (w .^ 2)
    return E -> sqrt(ab[1] + ab[2] * E)
end

"""
    resolution_floor_knots(e_min, e_max, n_knots, k_fwhm, fwhm)

Spline knots from `e_min` to `e_max` whose spacing is `max(c E, k_fwhm * fwhm(E))`:
constant fractional (logarithmic) spacing, except that knots are never closer than
`k_fwhm` detector resolution elements.  `c` is chosen so that exactly `n_knots`
knots span the range; `fwhm` is e.g. `detector_fwhm(...)`.

Why: B-spline coefficients for the incident spectrum that are closer together than
the detector can resolve have nearly identical folded responses, so a segment's
data constrain only their sum.  With log-parameterized coefficients that produces
knees and secondary modes in the per-segment background posterior (one function
taking over its neighbour's flux), which the Gaussian (Fisher) reparameterization
cannot follow.  Log-spaced knots from 0.2 keV are ~1 FWHM apart at the low end;
`k_fwhm = 2` removes the effect in offline checks on J0740.
"""
function resolution_floor_knots(e_min, e_max, n_knots, k_fwhm, fwhm)
    eg = range(e_min, e_max, length=20001)
    floor_spacing = k_fwhm .* fwhm.(eg)
    # u(E) = ∫ dE / spacing(E); knots are equally spaced in u.
    u(c) = cumsum(vcat(0.0, diff(eg) ./ max.(c .* eg[1:end-1], floor_spacing[1:end-1])))
    u(0.0)[end] >= n_knots - 1 || error("Only $(floor(Int, u(0.0)[end]) + 1) knots fit between $(e_min) and $(e_max) keV at $(k_fwhm) FWHM spacing; use fewer spectral components or a smaller k_fwhm.")
    lo, hi = 1e-8, 10.0   # u(c)[end] decreases with c
    for _ in 1:200
        c = sqrt(lo * hi)
        u(c)[end] > n_knots - 1 ? (lo = c) : (hi = c)
    end
    uu = u(lo)
    knots = [eg[clamp(searchsortedfirst(uu, t), 1, length(eg))] for t in range(0, uu[end], length=n_knots)]
    knots[1] = e_min; knots[end] = e_max
    return knots
end

"""
    construct_spline_spectral_bases(e_min, e_max, n_spec, spec_order, e_low, e_high, arf_response, rmf_response; knots=nothing)

Constructs spline bases for spectral modeling given energy bounds, number of
spectral bins, spline order, and instrument responses (ARF and RMF).  Returns
`(spline_to_pi_foreground, spline_to_pi_background)`, both of shape `(num_pi,
num_basis, num_segments)`, which give the mapping from spline basis coefficients
to PI indices within each ARF/RMF time segment.  The first matrix returned
incorporates the ARF effective areas, so is appropriate for converting a
spline-based spectral model with coefficients expressed in counts per second per
square cm per keV to expected counts per second in each PI bin; the second
matrix returned incorporates only the RMF, so is appropriate for converting a
spline-based spectral model with coefficients expressed in counts per second per
keV to expected counts per second in each PI bin.  The latter is used to model
the background spectrum, which need not respond to the effective area because it
need not follow the optical path of the foreground photons.
"""
function construct_spline_spectral_bases(e_min, e_max, n_spec, spec_order, e_low, e_high, arf_response, rmf_response; knots=nothing)
    egs = 0.5 .* (e_low .+ e_high)

    basis = construct_bspline_basis(e_min, e_max, n_spec, spec_order; knots=knots)

    spline_to_energy = zeros(Float32, length(egs), length(basis))
    for (i, e) in enumerate(egs)
        j, vals = basis(e)
        if j >= spec_order
            spline_to_energy[i, j:-1:j-spec_order+1] .= vals
        end # Otherwise outside the range of the basis functions, so all zero.
    end
    spline_to_energy = spline_to_energy .* reshape(e_high .- e_low, (:, 1))

    combined_response = rmf_response .* reshape(arf_response, (1, size(arf_response)...))

    spline_to_pi_combined = stack([combined_response[:,:,t] * spline_to_energy for t in axes(combined_response, 3)], dims=3)
    spline_to_pi = stack([rmf_response[:,:,t] * spline_to_energy for t in axes(rmf_response, 3)], dims=3)

    return (spline_to_pi_combined, spline_to_pi)
end

""" 
    segment_indices(times, segment_starts, segment_ends)

Given a vector of event times and segment start and end times, return the index
of the segment each event belongs to.
"""
function segment_indices(times, segment_starts, segment_ends)
    segment_indices = searchsortedfirst.((segment_starts,), times) .- 1
    @assert all((times .< segment_ends[segment_indices]) .&& (times .>= segment_starts[segment_indices])) "Some events do not fall within any segment."

    return segment_indices
end

"""
    background_estimate(segment_indices, segment_starts, segment_ends; stabilize=true)

Returns a rough estimate of the background count rate and associated uncertainty
in each segment given the segment index of each photon.  If `stabilize=true`,
each segment will have an extra 0.5 counts to avoid zero-rate estimates.
"""
function background_estimate(segment_indices, segment_starts, segment_ends; stabilize=true)
    n_seg = length(segment_starts)
    counts = zeros(n_seg)

    if stabilize
        counts .+= 0.5
    end
    for i in segment_indices
        counts[i] += 1.0
    end

    rates = counts ./ (segment_ends .- segment_starts)
    uncertainties = sqrt.(counts) ./ (segment_ends .- segment_starts)

    return rates, uncertainties
end

"""
    segment_fisher_estimate(segment_indices, segment_starts, segment_ends)

Returns an estimate of the Fisher information available about the background
(and foreground) rates in each observing segment.
"""
function segment_fisher_estimate(segment_indices, segment_starts, segment_ends)
    n_seg = length(segment_starts)

    Ts = segment_ends .- segment_starts

    counts = zeros(Int, n_seg)
    for si in segment_indices
        counts[si] += 1
    end

    fi = Ts.^2 ./ counts
    fi[counts .== 0] .= 0.0 # No information here (not quite true, but close enough)

    return fi
end

"""
    spectral_design_matrices(times, event_pi, fg_spline_basis, bg_spline_basis, spec_starts, spec_ends)

Construct design matrices for foreground and background spectral models given
event times, PI channels, spline bases, and segment start and end times. Returns
`(fg_design_matrix, bg_design_matrix)` where each has shape `(n_events,
n_spline_basis)`, and the `i`th row of each corresponds to the spline basis
evaluated at the PI channel of the `i`th event, with the appropriate segment
index determined by the event time.  The `fg` matrix incorporates the ARF
effective area for the source, while the `bg` matrix does not.
"""
function spectral_design_matrices(times, event_pi, fg_spline_basis, bg_spline_basis, spec_starts, spec_ends)
    n_events = length(times)
    n_spec = size(fg_spline_basis, 2)

    fg_design_matrix = zeros(Float64, n_events, n_spec)
    bg_design_matrix = zeros(Float64, n_events, n_spec)

    for i in 1:n_events
        segment_bin = searchsortedfirst(spec_starts, times[i]) - 1
        @assert times[i] >= spec_starts[segment_bin] && times[i] <= spec_ends[segment_bin] "Event time does not fall within any segment bin."

        # PI channels are numbered from 0 (NICER: 0-1500), but the response rows are
        # 1-based Julia indices: row r of the RMF (and so of the spline bases) is PI
        # channel r - 1.  (Checked against the RMF: the 1.000-1.005 keV bin peaks at row
        # 101, i.e. PI 100.)  Indexing by `event_pi[i]` directly would use the response
        # of the channel one below, a 10 eV gain offset.
        fg_design_matrix[i, :] .= fg_spline_basis[event_pi[i] + 1, :, segment_bin]
        bg_design_matrix[i, :] .= bg_spline_basis[event_pi[i] + 1, :, segment_bin]
    end

    return (fg_design_matrix, bg_design_matrix)
end

"""
    foreground_background_exposure(pi_min, pi_max, segment_starts, segment_ends, arf_starts, arf_ends, fg_spline_basis, bg_spline_basis)

Returns `(fg_exposure, bg_exposure)` where `fg_exposure` is a vector of size
`n_spec` that gives the total exposure to each of the spectral basis elements.
For the foreground elements, this is the total exposure in square-cm seconds;
for the background is it the exposure per segment in seconds.  This is used to
compute the expected number of counts from the constant term in the foreground,
and the expected number of counts from the background in each segment.
"""
function foreground_background_exposure(pi_min, pi_max, segment_starts, segment_ends, arf_starts, arf_ends, fg_spline_basis, bg_spline_basis)
    n_segments = length(segment_starts)
    n_spec = size(fg_spline_basis, 2)

    fg_exposure = zeros(Float64, n_spec, n_segments)
    bg_exposure = zeros(Float64, n_spec, n_segments)

    # Row r of the spline bases is PI channel r - 1 (PI is 0-based; see
    # `spectral_design_matrices`), so PI channels pi_min:pi_max are rows
    # (pi_min+1):(pi_max+1).
    pi_rows = (pi_min + 1):(pi_max + 1)
    summed_fg_basis = dropdims(sum(fg_spline_basis[pi_rows, :, :], dims=1), dims=1)
    summed_bg_basis = dropdims(sum(bg_spline_basis[pi_rows, :, :], dims=1), dims=1)

    for i in 1:n_segments
        segment_start = segment_starts[i]
        segment_end = segment_ends[i]

        T = segment_end - segment_start

        arf_bin = searchsortedfirst(arf_ends, segment_start)
        @assert segment_start >= arf_starts[arf_bin] && segment_end <= arf_ends[arf_bin] "Segment does not fall within any ARF bin."

        fg_exposure[:, i] .= T .* summed_fg_basis[:, arf_bin]
        bg_exposure[:, i] = T .* summed_bg_basis[:, arf_bin]
    end

    return (fg_exposure, bg_exposure)
end

"""
    phase_histogram_rates(phases, exposure_time)

Given photon `phases` in `[0, 1]` and total `exposure_time` (seconds), build a
histogram using a Scott-like rule specialized to unit-width support, replacing
`σ` with half the central 68% span (`0.68 / 2`):

`h_bin = 3.5 * 0.68 / 2 / n^(1/3)`, `n_bin = ceil(Int, 1 / h_bin)`.

Returns `(bin_edges, rates, rate_uncertainty)` where `bin_edges` has length
`n_bin + 1` and `rates` has length `n_bin`, in counts per second per unit phase
for each bin (i.e. rate conditioned on being in that phase interval).
"""
function phase_histogram_rates(phases, exposure_time)
    @assert exposure_time > 0 "Exposure time must be positive."
    @assert !isempty(phases) "At least one phase value is required."
    @assert all(0 .<= phases .<= 1) "All phases must lie in [0, 1]."

    n = length(phases)
    h_bin = 3.5 * 0.68 / 2 / n^(1 / 3)
    n_bin = ceil(Int, 1 / h_bin)

    bin_edges = collect(range(0.0, 1.0; length=n_bin + 1))
    counts = zeros(Int, n_bin)

    for p in phases
        # Include p == 1 in the final bin for right-edge closure.
        i = p == 1 ? n_bin : searchsortedfirst(bin_edges, p) - 1
        counts[i] += 1
    end

    bin_widths = diff(bin_edges)
    rates = counts ./ (exposure_time .* bin_widths)
    rate_uncertainty = sqrt.(counts) ./ (exposure_time .* bin_widths)
    return bin_edges, rates, rate_uncertainty
end

raw"""
    spec_fourier_model(cos_design_matrix, sin_design_matrix, fg_spectral_design_matrix, bg_spectral_design_matrix, event_segment_indices, fg_exposure, bg_exposure, info_log_bgs, fisher_log_bgs, fractional_variability; linking_only=false)

A spectral-photometric model for a pulsar's *pulsed* emission on top of a background
that varies between observing segments.

The Poisson intensity for a photon arriving in segment ``s`` at rotational phase
``\phi`` with PI channel ``c`` is

``\lambda = \sum_i R^\mathrm{bg}_{ci} B_{is} + \sum_i R^\mathrm{fg}_{ci} \sum_k \left[ C_{ik} \cos(2\pi k \phi) + S_{ik} \sin(2\pi k \phi) \right]``

where ``i`` runs over spectral B-spline basis elements.  ``R^\mathrm{fg}`` folds each
basis element through the ARF and RMF (`fg_spectral_design_matrix`), and ``R^\mathrm{bg}``
through the RMF only (`bg_spectral_design_matrix`).

All four design matrices are *event-major*, one column per event: the spectral ones are
`(n_spec, n_events)` and the cos/sin ones `(n_fourier, n_events)`.  Convert from the
row-per-event matrices of `spectral_design_matrices`/`cos_sin_matrices` with
`event_major` (`Float32` is fine, and faster, for the spectral ones).  The per-event
log-rate sum is computed by `rate_loglike` in one fused pass.

* **Foreground** is *only* the phase-variable (pulsed) part: Fourier coefficients
  ``C_{ik}, S_{ik}`` (`fg_coeffs_cos/sin`, in cts s⁻¹ cm⁻² keV⁻¹ per basis element).
  These are iid ``N(0, \sigma_k^2)`` within mode ``k``, with a per-mode scale
  `sigma_fg[k] = fractional_variability * est_fg_rate * dsigma_fg[k]` and
  `dsigma_fg[k] ~ HalfNormal(1)`.
* **Background** is *everything constant in phase*: instrumental and particle
  background, diffuse sky, field sources, and the pulsar's own unpulsed flux.  (NICER
  alone cannot separate the star's unpulsed flux from the rest.)  The per-segment
  coefficients ``B_{is}`` (`bg`) have a multivariate log-normal population,
  ``\log B_{\cdot s} \sim N(\mu, \Sigma)``, with `mu_log_bg`, `sigma_log_bg` and an
  `LKJCholesky(2)` correlation.

Because the Fourier terms integrate to zero over the many rotations in each segment, the
expected count total is ``\sum_{is} B_{is} E^\mathrm{bg}_{is}`` (`bg_exposure`), and a
per-segment Gaussian approximation to the log-likelihood of the log background,
computed treating all counts in a segment as background, applies directly.  It is given
in information form, ``\log L_s(x) \approx -\frac{1}{2} x^T F_s x + h_s^T x`` (up to a
constant), by `fisher_log_bgs` (``F_s``, positive semi-definite) and `info_log_bgs`
(``h_s``); see `segment_bg_linearization`.  The information form is used because ``F_s``
can be singular in directions the segment does not constrain, where the equivalent
centre ``F_s^{-1} h_s`` does not exist.  The approximation is used only to
*parameterize* the per-segment backgrounds (`log_bg = log_bg_hat + chol(S) *
log_bg_raw`, combining it with the population prior), not as an extra likelihood term.
The posterior is the exact unbinned Poisson likelihood.

`fg_exposure` is used only to set the reference scale `est_fg_rate` of the pulsed
coefficient prior.

`linking_only`, if set to `true`, skips every computation that only ever contributes a
log-density term (the per-segment background Cholesky solves and the per-event
`rate_loglike` sum) without affecting the value or distribution of any sampled site.  This
leaves the set, order and distributions of all `~` statements unchanged (so, for example,
`DynamicPPL.LogDensityFunction(model, ..., LinkAll())` still produces a correctly-ordered
unconstrained vector) while making a single model evaluation dramatically cheaper.  That is
useful for recovering just the unconstraining transform of an already-known parameter
draw.
"""

@model function spec_fourier_model(cos_design_matrix, sin_design_matrix, fg_spectral_design_matrix, bg_spectral_design_matrix, event_segment_indices, fg_exposure, bg_exposure, info_log_bgs, fisher_log_bgs, fractional_variability; linking_only::Bool=false)
    # Design matrices are *event-major*: one column per event (see `event_major`).
    n_fourier, n_counts = size(cos_design_matrix)
    n_spec, n_seg = size(bg_exposure)

    @assert size(sin_design_matrix) == (n_fourier, n_counts) "Sine design matrix must have size n_fourier, n_counts (event-major; see `event_major`)."
    @assert size(fg_spectral_design_matrix) == (n_spec, n_counts) "Foreground spectral design matrix must have size n_spec, n_counts (event-major; see `event_major`)."
    @assert size(bg_spectral_design_matrix) == (n_spec, n_counts) "Background spectral design matrix must have size n_spec, n_counts (event-major; see `event_major`)."
    @assert size(event_segment_indices) == (n_counts,) "Event segment indices must have size n_counts."
    @assert size(fg_exposure) == (n_spec, n_seg) "Foreground exposure must have size n_spec, n_seg."

    fg_exposure_spec = dropdims(sum(fg_exposure, dims=2), dims=2)
    bg_exposure_spec = dropdims(sum(bg_exposure, dims=2), dims=2)
    total_bg_exposure = sum(bg_exposure_spec)
    total_fg_exposure = sum(fg_exposure_spec)

    # Everything that is constant in rotational phase is background, so all counts are
    # (to an excellent approximation) background counts.
    est_bg_rate = n_counts / total_bg_exposure
    log_est_bg_rate = log(est_bg_rate)

    # Reference foreground-coefficient scale, used only to set the scale of the prior on
    # the pulsed (Fourier) coefficients below.  Defined exactly as in the earlier
    # constant-foreground model (half the counts over the foreground exposure) so that the
    # pulsed-coefficient prior is unchanged and fits can be compared directly.
    est_fg_rate = 0.5 * n_counts / total_fg_exposure

    mu_log_bg = Vector{Float64}(undef, n_spec)
    for i in eachindex(mu_log_bg)
        mu_log_bg[i] ~ Normal(log_est_bg_rate, 2)
    end
    mu_bg := exp.(mu_log_bg)

    sigma_log_bg = Vector{Float64}(undef, n_spec)
    for i in eachindex(sigma_log_bg)
        sigma_log_bg[i] ~ truncated(Normal(0.0, 1.0), 0.1, Inf)
    end

    cholesky_corr_log_bg ~ LKJCholesky(n_spec, 2.0)
    cholesky_cov_log_bg := Diagonal(sigma_log_bg) * Matrix(cholesky_corr_log_bg.L)
    # Guard against tanh saturation in the LKJCholesky bijection: when unconstrained
    # partial-correlation parameters are large, tanh(y) == ±1.0 exactly in floating
    # point, exhausting a row's "budget" and driving that row's diagonal entry to
    # exactly 0.  sigma_log_bg >= 0.1 doesn't help because the zero comes from
    # cholesky_corr_log_bg.L[i,i], not sigma.  Catch it here before L_lt \ ... throws
    # SingularException in generic_trimatdiv!.
    #
    # Use !all(>(0), ...) rather than minimum(...) <= 0: Julia's min(x, NaN) == x
    # (NaN is skipped when it trails), so minimum can return a positive value even when
    # a later diagonal entry is NaN, letting the guard pass silently.  !all(>(0), ...)
    # treats NaN as "not > 0" and always fires correctly.
    if !all(>(0), diag(cholesky_cov_log_bg))
        Turing.@addlogprob! -Inf
        return
    end
    cov_log_bg := cholesky_cov_log_bg * cholesky_cov_log_bg'

    # `log_bg_dist` and everything computed inside the `for j in 1:n_seg` loop below
    # `log_bg_raw[i, j] ~ Turing.Flat()`, other than that Flat() sampling statement itself,
    # only ever feeds into `@addlogprob!` (log-likelihood) terms or into `bg`/`log_bg`,
    # which are themselves only consumed later by more `@addlogprob!` terms (via
    # `rate_loglike`/`ex_cts`) -- never by the distribution of any later `~`-statement. So
    # when `linking_only` is set (used to cheaply recover just the unconstraining
    # transform of a parameter draw, e.g. to seed a NUTS mass matrix from a saved chain),
    # all of that per-segment Cholesky work and the final `rate_loglike` sum over every event
    # can be skipped entirely without changing the set, distributions, or order of any
    # `~`-statement -- only the accompanying log-density terms are omitted.
    log_bg_dist = linking_only ? nothing : MvNormal(mu_log_bg, PDMat(Cholesky(cholesky_cov_log_bg, :L, 0)))
    log_bg_raw = Matrix{Float64}(undef, n_spec, n_seg)
    log_bg = Matrix{Float64}(undef, n_spec, n_seg)
    for j in 1:n_seg
        for i in 1:n_spec
            log_bg_raw[i, j] ~ Turing.Flat()
        end

        linking_only && continue

        # The per-segment Gaussian approximation to the log-likelihood, in information
        # form (-1/2 x' F x + h' x), was computed treating every count in the segment as
        # background.  Since the only foreground is the pulsed part, which integrates to
        # zero over the many rotations in a segment, the constant rate in the segment
        # *is* the background, so it applies directly.
        F = fisher_log_bgs[j]
        h = info_log_bgs[j]

        # An important matrix is S^{-1} = (F + Sigma^{-1}) = F + (L^T)^{-1}
        # L^{-1} = (L^{T})^{-1} (L^T F L + I) L^{-1} Or S = L (L^T F L + I)^{-1}
        # L^T.  It is straightforward to show that (L^T F L + I)^{-1} is a
        # symmetric, PD matrix, so amenable to Cholesky.  We are jumping through
        # these hoops because we never want to materialize Sigma^{-1} for
        # stability reasons.
        H = cholesky_cov_log_bg' * F * cholesky_cov_log_bg + I
        H_choleksy = cholesky(Symmetric(H); check=false)
        # issuccess checks H_choleksy.info, but in rare edge cases dpotrf can set
        # info=0 yet still produce a zero on the diagonal (underflow during a later
        # pivot step).  Check the factor diagonal directly as a second line of defence.
        if !issuccess(H_choleksy) || !all(>(0), diag(H_choleksy.factors))
            Turing.@addlogprob! -Inf
            return
        end

        # Now we find S and Cholesky decomp it
        S = cholesky_cov_log_bg * (H_choleksy \ cholesky_cov_log_bg')
        S_chol = cholesky(Symmetric(S); check=false)
        if !issuccess(S_chol)
            Turing.@addlogprob! -Inf
            return
        end

        # We are approximating the log-posterior as
        #
        # -1/2 x' F x + h' x - 1/2 (x - mu)' Sigma^{-1} (x - mu)
        #
        # (h = F x0 if the likelihood approximation has a centre x0).  Thus the max
        # occurs at
        #
        # x_hat = (F + Sigma^{-1})^{-1} (h + Sigma^{-1} mu)
        #
        # But we want to make sure to never materialize Sigma^{-1} for stability, so re-write as
        #
        # x_hat = (F + Sigma^{-1})^{-1} Sigma^{-1} (Sigma h + mu)
        #
        # x_hat = (L^T^{-1} (L^T F L + I) L^{-1})^{-1} L^T^{-1} L^{-1} (Sigma h + mu)
        #
        # x_hat = L (L^T F L + I)^{-1} L^{-1} (Sigma h + mu)
        #
        # Or
        #
        # x_hat = L H^{-1} L^{-1} (Sigma h + mu)
        L_lt = LowerTriangular(cholesky_cov_log_bg)
        log_bg_hat = L_lt * (H_choleksy \ (L_lt \ (cov_log_bg * h + mu_log_bg)))

        log_bg[:, j] := log_bg_hat + S_chol.L * log_bg_raw[:, j]

        Turing.@addlogprob! logpdf(log_bg_dist, log_bg[:,j]) + sum(log.(diag(S_chol.L)))
    end
    linking_only || (bg := exp.(log_bg))

    # One shrinkage scale per Fourier mode (automatic relevance determination over
    # harmonics): strongly-detected modes (k = 1, 2) are not pulled toward zero by the
    # weak, prior-dominated high-k modes, and vice versa.  The energy dependence within a
    # mode remains white (iid across spectral basis elements).
    dsigma_fg = Vector{Float64}(undef, n_fourier)
    for k in 1:n_fourier
        dsigma_fg[k] ~ truncated(Normal(0.0, 1.0), 0.0, Inf)
    end
    sigma_fg := fractional_variability * est_fg_rate .* dsigma_fg

    dfg_coeffs_cos = Matrix{Float64}(undef, n_spec, n_fourier)
    dfg_coeffs_sin = Matrix{Float64}(undef, n_spec, n_fourier)
    for i in 1:n_spec
        for j in 1:n_fourier
            dfg_coeffs_cos[i, j] ~ Normal(0, 1)
            dfg_coeffs_sin[i, j] ~ Normal(0, 1)
        end
    end
    fg_coeffs_cos := dfg_coeffs_cos .* sigma_fg' # (n_spec, n_fourier) .* (1, n_fourier)
    fg_coeffs_sin := dfg_coeffs_sin .* sigma_fg'

    if !linking_only
        # This per-event sum (over every photon in the dataset) is by far the most
        # expensive part of a full model evaluation; skipped entirely when linking_only,
        # since `r`/`ex_cts` only ever produce `@addlogprob!` terms, never feed any
        # `~`-statement (there are none left below this point anyway).
        # Sum of log-rates over every event, in one fused pass (no per-event temporaries).
        # With no constant foreground, positivity of the rate requires each segment's
        # background to exceed the (ARF-scaled) pulsed swing at every event; a
        # non-positive rate anywhere returns -Inf.
        log_r_sum = rate_loglike(fg_spectral_design_matrix, fg_coeffs_cos, fg_coeffs_sin, cos_design_matrix, sin_design_matrix, bg_spectral_design_matrix, bg, event_segment_indices)
        isfinite(log_r_sum) || (Turing.@addlogprob! -Inf; return)
        Turing.@addlogprob! log_r_sum

        # The Fourier terms integrate to zero over the many rotations in each segment, so
        # only the background contributes to the expected number of counts.
        ex_cts = dot(bg, bg_exposure)
        Turing.@addlogprob! -ex_cts
    end

    return
end

"""
    event_major(design_matrix, T=eltype(design_matrix))

Convert an `(n_events, n)` design matrix (one row per event, as produced by
`spectral_design_matrices` and `cos_sin_matrices`) to the `(n, n_events)` *event-major*
layout that `spec_fourier_model` expects, with element type `T`.  In the event-major
layout each event's values are contiguous in memory, which is what the fused per-event
loop in `rate_loglike` needs.  The spectral design matrices are built from Float32
ARF/RMF data, so storing them as `Float32` loses nothing and halves their memory
traffic.
"""
event_major(design_matrix, T=eltype(design_matrix)) = Matrix{T}(permutedims(design_matrix))

"""
    rate_loglike(fg_spec, fg_coeffs_cos, fg_coeffs_sin, cos_dm, sin_dm, bg_spec, bg, event_segment_indices)

Returns ``\\sum_i \\log r_i`` over all events, where the Poisson rate at event ``i`` (in
segment ``s_i``) is

``r_i = \\sum_k F_{ki} \\sum_j \\left( C_{kj} c_{ji} + S_{kj} s_{ji} \\right) + \\sum_k B_{ki} b_{k s_i}``,

or `-Inf` if any ``r_i \\leq 0``.  All design matrices are event-major (`fg_spec`,
`bg_spec`: `(n_spec, n_events)`; `cos_dm`, `sin_dm`: `(n_fourier, n_events)`; see
`event_major`); `fg_coeffs_cos/sin` are `(n_spec, n_fourier)` and `bg` is
`(n_spec, n_segments)`.

This is a single fused pass with no per-event temporaries.  That matters for Enzyme's
reverse mode, which would otherwise allocate (and shadow) several length-`n_events`
arrays per gradient; here the backward pass needs only the per-event rate.  Accumulation
is in (at least) Float64 regardless of the design matrices' element type.
"""
function rate_loglike(fg_spec, fg_coeffs_cos, fg_coeffs_sin, cos_dm, sin_dm, bg_spec, bg, event_segment_indices)
    T = promote_type(eltype(fg_coeffs_cos), eltype(fg_coeffs_sin), eltype(bg), Float64)
    n_spec = size(fg_spec, 1)
    n_fourier = size(cos_dm, 1)
    ll = zero(T)
    @inbounds for i in axes(fg_spec, 2)
        s = event_segment_indices[i]
        r = zero(T)
        for k in 1:n_spec
            u = zero(T)
            for j in 1:n_fourier
                u += fg_coeffs_cos[k, j] * cos_dm[j, i] + fg_coeffs_sin[k, j] * sin_dm[j, i]
            end
            r += fg_spec[k, i] * u + bg_spec[k, i] * bg[k, s]
        end
        r > 0 || return T(-Inf)
        ll += log(r)
    end
    return ll
end

"""
    husl_wheel(n)

Produce a color wheel of `n` "distinguishable" colors in the LCHuv color space,
which is designed to be perceptually uniform.  This can be used for plotting
multiple chains in a traceplot, for example.
"""
function husl_wheel(n)
    return [LCHuv(65, 90, h) for h in range(0, stop=360, length=n+1)][1:end-1]
end

"""
    traceplot(chain; var_names=nothing)

Produce a traceplot of the posterior samples in `chain`, which is an ArviZ trace
object.  If `var_names` is provided, only plot those variables; otherwise, plot
all variables in the posterior.  The traceplot shows the marginal density of
each variable across all chains (left column) and the trace of each variable
across iterations for each chain (right column), with different colors for
different chains.
"""
function traceplot(chain; var_names=nothing)
    p = chain.posterior

    if var_names !== nothing
        vars = var_names
    else
        vars = keys(p)
    end

    f = Figure(size=(800, 200*length(vars)))
    for (i, var) in enumerate(vars)
        zs = p[var]
        c = dims(zs, :chain)
        ds = otherdims(zs, (:chain, :draw))
        
        all_ds = (c, ds...)

        zs_merge = mergedims(zs, all_ds => :merged_chain)
        n = size(zs_merge, :merged_chain)

        adens = Axis(f[i,1], xlabel=String(var), palette=(color = husl_wheel(n), patchcolor = husl_wheel(n),))
        atrace = Axis(f[i,2], xlabel="Iteration", ylabel=String(var), palette=(color = husl_wheel(n), patchcolor = husl_wheel(n),))

        for c in dims(zs_merge, :merged_chain)
            z = vec(zs_merge[merged_chain=At(c)])

            # h_est = 3.5 * (quantile(z, 0.84) - quantile(z, 0.16)) / 2 / length(z)^(1/3) # Scott's rule, replacing std with equivalent quantile range
            # n_bins = ceil(Int, (maximum(z) - minimum(z)) / h_est)

            # hist!(adens, vec(z); bins=n_bins, label=nothing, norm=:pdf)
            density!(adens, vec(z); label=nothing)
            lines!(atrace, vec(z); label=nothing)
        end
    end

    return f
end

"""
    median_and_bands(array; q=((0.16, 0.84), (0.025, 0.975)))

Given an array of posterior samples with dimensions `:chain` and `:draw`,
compute the median and credible intervals across those dimensions.  The `q`
argument specifies the quantiles to compute for the credible intervals; by
default, it computes the 68% credible interval (between the 16th and 84th
percentiles) and the 95% credible interval (between the 2.5th and 97.5th
percentiles).  The output is a tuple of `(median, lower_uppers)` where `median`
is the median across chains and draws, and `lower_uppers` is a tuple of tuples
of `(lower, upper)` for each pair of quantiles specified in `q`.
"""
function median_and_bands(array; q=((0.16, 0.84), (0.025, 0.975)))
    m = dropdims(median(array, dims=(:chain, :draw)), dims=(:chain, :draw))
    lower_uppers = map(q) do qq
        lower = dropdims(mapslices(x -> quantile(vec(x), qq[1]), array; dims=(:chain, :draw)), dims=(:chain, :draw))
        upper = dropdims(mapslices(x -> quantile(vec(x), qq[2]), array; dims=(:chain, :draw)), dims=(:chain, :draw))
        return (lower, upper)
    end
    return (m, lower_uppers)
end

"""
    foreground_background_lightcurves_segment(trace, phases, segment_index, pi_min, pi_max, segment_starts, segment_ends, arf_starts, arf_ends, fg_spline_basis, bg_spline_basis)

Returns `(fg_lightcurve, bg_lightcurve, total_lightcurve)` for the segment with
index `segment_index` given the posterior samples in `trace`, the photon
`phases`, the segment start and end times, the ARF start and end times, and the
foreground and background spline bases.  The lightcurves are returned as
DimArrays.  The `phases` argument should be a DimArray with a dimension of
`:phase`; the returned lightcurves will have the same dimension.

`fg_lightcurve` gives the foreground contribution to the lightcurve,
`bg_lightcurve` gives the background contribution, and `total_lightcurve` gives
the total (foreground + background) contribution.  The lightcurves are in units
of counts per second as a function of phase.
"""
function foreground_background_lightcurves_segment(trace, phases, segment_index, analysis_segment_index, pi_min, pi_max, segment_starts, segment_ends, arf_starts, arf_ends, fg_spline_basis, bg_spline_basis)
    T = segment_ends[segment_index] - segment_starts[segment_index]
    p = trace.posterior
    
    fg_exposure_array, bg_exposure_array = foreground_background_exposure(pi_min, pi_max, [segment_starts[segment_index]], [segment_ends[segment_index]], arf_starts, arf_ends, fg_spline_basis, bg_spline_basis)
    fg_exposure_single = fg_exposure_array[:, 1]
    bg_exposure_single = bg_exposure_array[:, 1]

    # We actually don't want the *total* exposure---we want the exposure *per
    # time* so that the lightcurve is in units of counts per second.
    fg_exposure_single ./= T
    bg_exposure_single ./= T

    fg_exposure = DimArray(fg_exposure_single, dims(p, :spec))
    bg_exposure = DimArray(bg_exposure_single, dims(p, :spec))

    cmm, smm = cos_sin_matrices(phases, size(p, :fourier))
    cm = DimArray(cmm, (Dim{:phase}(phases), dims(p, :fourier)))
    sm = DimArray(smm, (Dim{:phase}(phases), dims(p, :fourier)))

    fg_lightcurve_variable = dropdims(sum(@d(p.fg_coeffs_cos .* cm .+ p.fg_coeffs_sin .* sm), dims=:fourier), dims=:fourier)
    # The foreground is the pulsed (phase-variable) part only; everything constant in
    # phase is in the background.
    fg_lightcurve = dropdims(sum(@d(fg_exposure .* fg_lightcurve_variable), dims=:spec), dims=:spec)

    bg_lightcurve_unsummed = @d bg_exposure .* p.bg[segment=At(analysis_segment_index)] .+ 0.0 .* cm[fourier=At(1)] # Add zero times a phase array to it has a phase dimension
    bg_lightcurve = dropdims(sum(bg_lightcurve_unsummed, dims=:spec), dims=:spec)

    total_lightcurve = @d fg_lightcurve .+ bg_lightcurve

    (fg_lightcurve, bg_lightcurve, total_lightcurve)
end

@model function single_segment_bg_only_model(spectral_design_matrix, exposure, mu_log_bg, sigma_log_bg)
    n_counts, n_spec = size(spectral_design_matrix)

    log_bg_raw = Vector{Float64}(undef, n_spec)
    for i in eachindex(log_bg_raw)
        log_bg_raw[i] ~ Normal(0, 1)
    end
    log_bg := mu_log_bg .+ sigma_log_bg .* log_bg_raw
    bg := exp.(log_bg)

    r = spectral_design_matrix * bg
    Turing.@addlogprob! sum(log.(r))

    ex_cts = dot(bg, exposure)
    Turing.@addlogprob! -ex_cts

    return
end

function segment_bg_mle_and_information(spectral_design_matrix, exposure, mu_log_bg, sigma_log_bg)
    n_spec = size(spectral_design_matrix, 2)
    model = single_segment_bg_only_model(spectral_design_matrix, exposure, mu_log_bg, sigma_log_bg)
    # Initialize at the prior mean (log_bg_raw = 0 → log_bg = mu_log_bg) to avoid the optimizer
    # starting with bg ≈ 0, which gives log(r) = -Inf and breaks gradients before the prior can act.
    init_params = InitFromParams((log_bg_raw = zeros(n_spec),))
    map_estimate = maximum_a_posteriori(model; initial_params = init_params)

    return map_estimate.params[@varname(log_bg)], StatsBase.informationmatrix(map_estimate)
end

"""
    bg_loglike_grad_hess(x, spectral_design_matrix, exposure)

Exact unbinned Poisson log-likelihood of a set of events under a background-only model
with log basis coefficients `x` (`bg = exp.(x)`), `sum(log.(D * bg)) - dot(bg, exposure)`,
together with its gradient and Hessian with respect to `x`.  `spectral_design_matrix`
(`D`) is row-per-event.  Returns `(logL, gradient, Hessian)`.
"""
function bg_loglike_grad_hess(x, spectral_design_matrix, exposure)
    b = exp.(x)
    r = spectral_design_matrix * b
    W = spectral_design_matrix ./ r          # W[e, k] = D[e, k] / r[e]
    g = b .* (vec(sum(W, dims=1)) .- exposure)
    Bm = W .* b'
    H = Diagonal(g) - Bm' * Bm               # d^2/dx_k dx_l
    # `init`: some segments have no events in the PI band (the full data set has a few),
    # and the log-likelihood is then just the exposure term.
    return sum(log, r; init=zero(eltype(r))) - dot(b, exposure), g, Symmetric(Matrix(H))
end

"""
    bg_regularized_mode(spectral_design_matrix, exposure, x_ref, tau; maxiter=1000, gtol=1e-6)

Maximize `logL(x) - |x - x_ref|^2 / (2 tau^2)` (see `bg_loglike_grad_hess`), starting from
`x_ref`, by Levenberg-Marquardt-damped Newton steps on the Hessian projected onto the
positive-definite cone (the log-likelihood is not concave in `x` in general).
Deterministic.  Returns `(x, converged)`.
"""
function bg_regularized_mode(spectral_design_matrix, exposure, x_ref, tau; maxiter=1000, gtol=1e-6)
    tau2 = tau^2
    # Names inside `objective` must differ from (or be declared `local` against) the
    # enclosing function's `f, g, H`: a closure that assigns to an enclosing local
    # overwrites it, which would clobber the current point's values with a rejected
    # trial step's.
    function objective(xt)
        local ft, gt, Ht = bg_loglike_grad_hess(xt, spectral_design_matrix, exposure)
        # A trial step can overflow exp(x); report it as -Inf so it is rejected (the
        # NaN-laden Hessian would otherwise throw in `Symmetric - I`).
        isfinite(ft) && all(isfinite, Ht) || return -Inf, gt, Ht
        return ft - sum(abs2, xt .- x_ref) / (2tau2), gt .- (xt .- x_ref) ./ tau2, Ht - I / tau2
    end
    x = collect(float.(x_ref))
    f, g, H = objective(x)
    lambda = 1e-3
    for _ in 1:maxiter
        norm(g) < gtol && return x, true
        ev = eigen(-H)
        Hpd = ev.vectors * Diagonal(max.(ev.values, 1e-8)) * ev.vectors'
        xn = x + (Hpd + lambda * I) \ g
        fn, gn, Hn = objective(xn)
        if isfinite(fn) && fn >= f
            x, f, g, H = xn, fn, gn, Hn
            lambda = max(lambda / 3, 1e-12)
        else
            lambda *= 5
            lambda > 1e12 && break
        end
    end
    return x, norm(g) < gtol
end

"""
    segment_bg_linearization(spectral_design_matrix, exposure, x_ref, tau)

Gaussian approximation, in information form, to one segment's background log-likelihood
(see `bg_loglike_grad_hess`): `logL(x) ≈ const - 1/2 x' F x + h' x`.  It is taken at the
mode `x_p` of the segment's likelihood under a weak prior `N(x_ref, tau^2 I)` (with
`x_ref` a stacked fit to all segments), not at the segment's own MLE: where the basis is
finer than a single segment can resolve, the likelihood has curved, nearly flat ridges,
and its curvature at the MLE (which can sit anywhere along a ridge) says little about the
curvature where the population puts the posterior.  `F` is the negative Hessian at `x_p`
with negative eigenvalues set to zero, and `h = F x_p + gradient(x_p)`, so the
approximation matches the log-likelihood's gradient and (projected) curvature at `x_p`.
Returns `(F, h, x_p, converged)`.
"""
function segment_bg_linearization(spectral_design_matrix, exposure, x_ref, tau)
    x_p, converged = bg_regularized_mode(spectral_design_matrix, exposure, x_ref, tau)
    _, g, H = bg_loglike_grad_hess(x_p, spectral_design_matrix, exposure)
    ev = eigen(-H)
    F = Matrix(Symmetric(ev.vectors * Diagonal(max.(ev.values, 0.0)) * ev.vectors'))
    return F, F * x_p + g, x_p, converged
end

# Passing a DiagEuclideanMetric instance to NUTS sets the initial M⁻¹ = metric_diag
# (posterior covariance diagonal ≈ optimal diagonal preconditioning) and seeds the
# WelfordVar mass-matrix adaptor at this value so warmup refines rather than discards it.
#
# AdvancedHMC.NUTS hardcodes init_buffer/term_buffer/window_size inside make_adaptor
# with no constructor kwargs to override them.  NUTSCustomBuffer is a minimal subtype
# that mirrors NUTS exactly but forwards the three buffer sizes to StanHMCAdaptor.
# All other AbstractHMCSampler interface methods (make_metric, make_step_size,
# make_integrator, make_initial_params) fall through to the generic dispatches on
# AbstractHMCSampler, which only require the .metric and .integrator fields.
struct NUTSCustomBuffer{
    T<:Real,
    I<:Union{Symbol,AdvancedHMC.AbstractIntegrator},
    M<:Union{Symbol,AdvancedHMC.AbstractMetric},
} <: AdvancedHMC.AbstractHMCSampler
    δ::T
    max_depth::Int
    Δ_max::T
    integrator::I
    metric::M
    init_buffer::Int
    term_buffer::Int
    window_size::Int
end
function NUTSCustomBuffer(
    δ;
    max_depth=10,
    Δ_max=1000.0,
    integrator=:leapfrog,
    metric=:diagonal,
    init_buffer=75,
    term_buffer=50,
    window_size=25,
)
    T = typeof(float(δ))
    return NUTSCustomBuffer(
        T(δ), max_depth, T(Δ_max), integrator, metric, init_buffer, term_buffer, window_size
    )
end
AdvancedHMC.sampler_eltype(spl::NUTSCustomBuffer) = typeof(spl.δ)
function AdvancedHMC.make_adaptor(
    spl::NUTSCustomBuffer,
    metric::AdvancedHMC.AbstractMetric,
    integrator::AdvancedHMC.AbstractIntegrator,
)
    return StanHMCAdaptor(
        MassMatrixAdaptor(metric),
        StepSizeAdaptor(spl.δ, integrator);
        init_buffer=spl.init_buffer,
        term_buffer=spl.term_buffer,
        window_size=spl.window_size,
    )
end
function AdvancedHMC.make_kernel(
    spl::NUTSCustomBuffer, integrator::AdvancedHMC.AbstractIntegrator
)
    return HMCKernel(
        Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn(spl.max_depth, spl.Δ_max))
    )
end


end # module PulsarLightcurveExtraction
