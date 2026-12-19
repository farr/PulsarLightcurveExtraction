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
export construct_bspline_basis
export construct_spline_spectral_bases
export segment_indices
export background_estimate
export segment_fisher_estimate
export spectral_design_matrices
export foreground_background_exposure
export phase_histogram_rates
export spec_fourier_model
export husl_wheel
export traceplot
export median_and_bands
export foreground_background_lightcurves_segment
export single_segment_bg_only_model
export segment_bg_mle_and_information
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
    construct_bspline_basis(e_min, e_max, n_spec, spec_order)

Returns the B-spline basis object with the given energy limits, number of basis
elements, and order.  The knots are placed logarithmically in energy.
"""
function construct_bspline_basis(e_min, e_max, n_spec, spec_order)
    knots = exp.(range(log(e_min), log(e_max), length=n_spec-2))
    return BSplineBasis(BSplineOrder(spec_order), knots)
end

"""
    construct_spline_spectral_bases(e_min, e_max, n_spec, spec_order, e_low, e_high, arf_response, rmf_response)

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
function construct_spline_spectral_bases(e_min, e_max, n_spec, spec_order, e_low, e_high, arf_response, rmf_response)
    egs = 0.5 .* (e_low .+ e_high)
    
    basis = construct_bspline_basis(e_min, e_max, n_spec, spec_order)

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

        fg_design_matrix[i, :] .= fg_spline_basis[event_pi[i], :, segment_bin]
        bg_design_matrix[i, :] .= bg_spline_basis[event_pi[i], :, segment_bin]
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

    summed_fg_basis = dropdims(sum(fg_spline_basis[pi_min:pi_max, :, :], dims=1), dims=1)
    summed_bg_basis = dropdims(sum(bg_spline_basis[pi_min:pi_max, :, :], dims=1), dims=1)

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
    spec_fourier_model(design_matrix, event_segment_indices, event_spectral_indices, event_sensitive_areas, segment_Ts, energy_bin_exposure, est_log_bg, est_log_bg_uncert, fg_scale)

WARNING: this docstring is out of date and needs updating!!
A spectral-photometric model for a pulsar phasecurve with a varying background.

The background is modeled as a constant rate of detected photons in each
observing segment (observations are segmented according to discrete observing
intervals on the ISS).  The foreground is modeled as a linear combination of the
basis functions that comprise the columns of the design matrix.  Both background
and foreground are also decomposed spectrally, by probability-per-energy-bin
(the background is assumed to be spectrally constant---not a good assumption,
but it likely doesn't matter much for the fit, and makes things a lot
easier---while each foreground Fourier component gets its own spectral
decomposition). So, in segment ``i``, the background detection rate in energy
bin ``j`` is given by 

``\frac{\mathrm{d} N}{\mathrm{d} t} = B_i p^{\mathrm{bg}}_j``

for all photons that arrive in segment ``i``.  The foreground detection rate
varies by photon arrival phase relative to the radio pulse of the neutron star,
and is given at the arrival time of photon ``i`` by 

``\frac{\mathrm{d} N}{\mathrm{d} t_i} = \mathrm{Area}_i \left( A_\mathrm{const}
p^{\mathrm{fg},\mathrm{const}}_j + \sum_{k} M_{ik} A_k p^{\mathrm{fg},k}_j
\right) ``

for basis function coefficients ``A_k`` plus a constant term,
``A_\mathrm{const}``.  ``\mathrm{Area}_i`` is the effective area for the arrival
of the ``i``th photon.  

The model assumes that the basis functions integrate to zero over the pulsar
phase (as would be expected for a Fourier decomposition, for example).  The
`energy_bin_exposure` is the time-and-mean-area associated with each energy bin
to compute the expected number of counts from the constant term in the
foreground; so that the total expected photon count over all segments is given
by 

``N_\mathrm{exp} = \sum_i B_i T_i + A_\mathrm{const} \sum_j
p^{\mathrm{fg},\mathrm{const}}_j E_j``

with ``T_i`` the observing time of segment ``i``, and ``E_j`` the exposure for
energy bin ``j``.  The model fits the background count rates ``B_i``, the
foreground basis function coefficients ``A_k``, and the foreground and
background spectra ``p^{\mathrm{bg}/\mathrm{fg}}_j`` as parameters.  The fit is
performed using a hierarchical model with partial pooling (sometimes also called
a "random effects" model in a regression context), where the background rates
``B_i`` are given a normal prior with a mean and s.d. that are, in turn,
parameters; and the foreground basis function coefficients ``A_k`` are given a
zero-mean normal prior with a s.d. that is, in turn, a model parameter (zero
mean because we imagine that the design matrix columns are the sin and cos
components of a Fourier basis, and we want an isotropic prior in phase).
Allowing the mean and s.d. of these priors to be parameters lets the model learn
the typical background and the dispersion of the background and foreground
coefficients and use this information to inform the estimates of the set of
coefficients collectively.

The phase-varying parts of the model are encoded in the `design_matrix` which
should have shape `n_photons, n_components`, where `n_components` is the number
of basis functions used to model the phase curve (e.g., Fourier components; see
`cos_sin_matrices` above).  If the design matrix incorporates the sensitive area
of the detector for each photon (e.g. by multiplying the corresponding row by
the effective area at the PI energy for that photon), then the foreground
coefficients will be in units of counts per square cm per second, and the
`fg_scale` parameter should be set according to the typical amount of foreground
that is reasonable in those units.

`event_segment_indices` gives the background segment in which each photon falls.

`event_spectral_indices` gives the energy bin in which each photon falls.

`segment_Ts` gives the total observing time for each segment.

`est_log_bg` and `est_log_bg_uncert` are estimates of the log-rate of the
background and the associated uncertainty in each segment.  Since for many
segments the background count rate is very high, the ``B_i`` parameters are very
precisely measured; these estimates are used to help guide the sampler to the
narrow peak of the posterior density and help it to more efficiently explore in
this tightly-constrained region.  See `estimate_log_bg` above to produce these
quantities.

`est_bg_spec` and `est_bg_spec_uncert` function similarly for the background
spectrum, which is also extremely well-determined (by many thousands of counts
per bin); see `estimate_bg_spec` above to produce these quantities.

`mu_log_fg_const` and `sigma_log_fg_const` are used to set a prior on the
constant part of the foreground, and should be estimates of the expected log
counts per square cm per second in the constant part of the foreground, and the
uncertainty on that estimate.  This is used to help guide the sampler to the
region of parameter space where the foreground is reasonably consistent with the
data, which can help it to more efficiently explore the posterior density.

`fg_scale` is used to set a prior on the foreground dispersion parameter,
`sigma_fg` (if, for example, the design matrix carries units of effective area,
with sin and cos modulations according to a Fourier basis, then the ``A_k`` have
units of counts per time per area, and `fg_scale` should be set according to the
typical amount of foreground that is reasonable).

The model that is returned is suitable for sampling with Turing.jl samplers.

`linking_only`, if set to `true`, skips every computation that only ever
contributes a log-density term (the per-segment background Cholesky solves and
the per-event `compute_r` sum) without affecting the value or distribution of
any sampled site. This leaves the set, order, and distributions of all `~`
statements unchanged (so e.g. `DynamicPPL.LogDensityFunction(model, ...,
LinkAll())` still produces a correctly-ordered unconstrained vector) while
making a single model evaluation dramatically cheaper -- useful for recovering
just the unconstraining transform of an already-known parameter draw.
"""

@model function spec_fourier_model(cos_design_matrix, sin_design_matrix, fg_spectral_design_matrix, bg_spectral_design_matrix, event_segment_indices, fg_exposure, bg_exposure, mle_log_bgs, fisher_log_bgs, fractional_variability; linking_only::Bool=false)
    n_counts, n_fourier = size(cos_design_matrix)
    n_spec, n_seg = size(bg_exposure)

    @assert size(sin_design_matrix) == (n_counts, n_fourier) "Sine design matrix must have size n_counts, n_fourier."
    @assert size(fg_spectral_design_matrix) == (n_counts, n_spec) "Foreground spectral design matrix must have size n_counts, n_spec."
    @assert size(bg_spectral_design_matrix) == (n_counts, n_spec) "Background spectral design matrix must have size n_counts, n_spec."
    @assert size(event_segment_indices) == (n_counts,) "Event segment indices must have size n_counts."
    @assert size(fg_exposure) == (n_spec, n_seg) "Foreground exposure must have size n_spec, n_seg."

    fg_exposure_spec = dropdims(sum(fg_exposure, dims=2), dims=2)
    bg_exposure_spec = dropdims(sum(bg_exposure, dims=2), dims=2)
    total_bg_exposure = sum(bg_exposure_spec)
    total_fg_exposure = sum(fg_exposure_spec)

    est_bg_rate = 0.5 * n_counts / total_bg_exposure
    est_fg_rate = 0.5 * n_counts / total_fg_exposure

    log_est_bg_rate = log(est_bg_rate)
    log_est_fg_rate = log(est_fg_rate)

    # log_total_counts = log(exp(log_fg_const)*fg_exposure + exp(mu_log_bg)*bg_exposure) 
    #
    # => An estimate of the total number of counts attributable to each spectral
    # bin.  This parameter gets well-constrained with a lot of data, while the
    # fg/mu_log_bg parameters exhibit a funnel geometry that makes the sampler
    # struggle
    dlog_total_counts = Vector{Float64}(undef, n_spec)
    log_total_counts = Vector{Float64}(undef, n_spec)
    for i in eachindex(log_total_counts)
        log_est_ct = logaddexp(log_est_bg_rate + log(bg_exposure_spec[i]), log_est_fg_rate + log(fg_exposure_spec[i]))
        dlog_total_counts[i] ~ Turing.Flat() # Prior will be put on later
        log_total_counts[i] := log_est_ct + dlog_total_counts[i] / exp(log_est_ct / 2) # No Jacobian needed, since transformation is data-dependent
    end

    log_fg_coeff_const = Vector{Float64}(undef, n_spec)
    for i in eachindex(log_fg_coeff_const)
        log_fg_coeff_const[i] ~ truncated(Normal(log_est_fg_rate, 4), nothing, log_total_counts[i] - log(fg_exposure_spec[i]))
    end
    fg_coeff_const := exp.(log_fg_coeff_const)

    mu_log_bg = Vector{Float64}(undef, n_spec)
    for i in eachindex(mu_log_bg)
        mu_log_bg[i] := logdiffexp(log_total_counts[i] - log(fg_exposure_spec[i]), log_fg_coeff_const[i]) + log(fg_exposure_spec[i]) - log(bg_exposure_spec[i])
        Turing.@addlogprob! logpdf(Normal(log_est_bg_rate, 4), mu_log_bg[i]) + log_total_counts[i] - mu_log_bg[i] # logpdf(mu_log_bg) + log(Jacobian(mu_log_bg -> log_total_counts))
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
    # `compute_r`/`ex_cts`) -- never by the distribution of any later `~`-statement. So
    # when `linking_only` is set (used to cheaply recover just the unconstraining
    # transform of a parameter draw, e.g. to seed a NUTS mass matrix from a saved chain),
    # all of that per-segment Cholesky work and the final `compute_r` sum over every event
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

        # An issue that we face is that the Fisher and MLE was computed assuming
        # that the total counts are *all* attributable to the background; but we
        # now have some foreground contribution as well.  Roughly:
        #
        # log_total = logaddexp(log_fg_const + log_exposure_fg -
        # log_exposure_bg, log_bg)
        #
        # So we first transform the MLE (as long as the MLE estimate is greater
        # than the FG contribution; otherwise we set the Fisher components to
        # zero, because the measured MLE is dominated by the foreground, and we
        # have no constraint on the background.
        F_total = fisher_log_bgs[j]
        x0_total = mle_log_bgs[j]

        x0 = Vector{Float64}(undef, n_spec)
        gradient = Vector{Float64}(undef, n_spec)
        F = Matrix{Float64}(undef, n_spec, n_spec)
        for i in 1:n_spec
            log_fg_contrib = log_fg_coeff_const[i] + log(fg_exposure[i,j]) - log(bg_exposure[i,j])

            if x0_total[i] > log_fg_contrib
                x0[i] = logdiffexp(x0_total[i], log_fg_contrib)
                gradient[i] = exp(x0[i] - x0_total[i])
            else
                # Zero-out this part of the Fisher, run completely off the prior for this component.
                x0[i] = 0.0
                gradient[i] = 0.0
            end
        end

        for k in 1:n_spec
            for l in 1:n_spec
                F[k,l] = F_total[k,l] * gradient[k] * gradient[l]
            end
        end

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
        # -1/2 ( (x - x0)' F (x - x0) + (x - mu)' Sigma^{-1} (x - mu) )
        #
        # Thus the max occurs at
        #
        # x_hat = (F + Sigma^{-1})^{-1} (F x0 + Sigma^{-1} mu)
        #
        # But we want to make sure to never materialize Sigma^{-1} for stability, and we would like to stay in the realm of so re-write as
        #
        # x_hat = (F + Sigma^{-1})^{-1} Sigma^{-1} (Sigma F x0 + mu)
        #
        # x_hat = (L^T^{-1} (L^T F L + I) L^{-1})^{-1} L^T^{-1} L^{-1} (Sigma F x0 + mu)
        #
        # x_hat = L (L^T F L + I)^{-1} L^{-1} (Sigma F x0 + mu)
        #
        # Or
        #
        # x_hat = L H^{-1} L^{-1} (Sigma F x0 + mu)
        ΣF = cov_log_bg * F
        L_lt = LowerTriangular(cholesky_cov_log_bg)
        log_bg_hat = L_lt * (H_choleksy \ (L_lt \ (ΣF * x0 + mu_log_bg)))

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
        r = compute_r(fg_spectral_design_matrix, fg_coeff_const, fg_coeffs_cos, fg_coeffs_sin, cos_design_matrix, sin_design_matrix, bg_spectral_design_matrix, bg, event_segment_indices)
        any(<=(0), r) && (Turing.@addlogprob! -Inf; return)
        Turing.@addlogprob! sum(log.(r))

        ex_cts = dot(fg_coeff_const, fg_exposure_spec) + dot(bg, bg_exposure)
        Turing.@addlogprob! -ex_cts
    end

    return
end

function compute_r(fg_spectral_design_matrix, fg_coeff_const,
                   fg_coeffs_cos, fg_coeffs_sin,
                   cos_design_matrix, sin_design_matrix,
                   bg_spectral_design_matrix, bg, event_segment_indices)
    @tullio threads=false r[i] := fg_spectral_design_matrix[i,k] * fg_coeff_const[k] +
                    fg_spectral_design_matrix[i,k] * fg_coeffs_cos[k,j] * cos_design_matrix[i,j] +
                    fg_spectral_design_matrix[i,k] * fg_coeffs_sin[k,j] * sin_design_matrix[i,j] +
                    bg_spectral_design_matrix[i,k] * bg[k, event_segment_indices[i]]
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
    fg_lightcurve = dropdims(sum(@d(fg_exposure .* (p.fg_coeff_const .+ fg_lightcurve_variable)), dims=:spec), dims=:spec)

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
