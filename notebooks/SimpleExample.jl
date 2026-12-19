## Imports
using ArviZ
using CairoMakie
using DimensionalData
using Distributions
using Enzyme
using Random
using Turing

## Sampling Parameters
num_samples = 1000
num_warmup = num_samples
target_accept = 0.8

## Data parameters
N = 10000

mean_log_exposure = log(10.0)
std_log_exposure = 1.0

mean_log_bg = log(1.0)
std_log_bg = 1.0

fg = 1.0

exposures = rand(LogNormal(mean_log_exposure, std_log_exposure), N)
log_bgs = rand(Normal(mean_log_bg, std_log_bg), N)
bgs = exp.(log_bgs)

ex_counts = exposures .* (bgs .+ fg)
counts = rand.(Poisson.(ex_counts))

## The Model
@model function model(counts, exposures)
    N = length(counts)

    mean_log_bg ~ Normal(log(1.0), 1.0)
    std_log_bg ~ Exponential(1.0)

    log_fg ~ Normal(log(0.1), 2.0)
    fg := exp(log_fg)

    log_bg = Vector{Float64}(undef, N)
    bg = Vector{Float64}(undef, N)
    for i in eachindex(counts)
        log_bg[i] ~ Normal(mean_log_bg, std_log_bg)
        bg[i] := exp(log_bg[i])

        ex_count = exposures[i] * (bg[i] + fg)
        counts[i] ~ Poisson(ex_count)
    end
end

## Fit it
m = model(counts, exposures)
t = sample(m, NUTS(num_warmup, target_accept; adtype=AutoEnzyme(mode=Enzyme.set_runtime_activity(Enzyme.Reverse))), num_warmup+num_samples)
c = from_mcmcchains(t)

## Compute some summary statistics
fg_segment_snr = fg .* exposures ./ sqrt.((fg .+ bgs) .* exposures)
total_fg_snr = sqrt(sum(fg_segment_snr .^ 2))
max_fg_segment_snr = maximum(fg_segment_snr)

## And some empirical statistics
fg_empirical_snr = median(c.posterior.fg) / (quantile(vec(c.posterior.fg), 0.84) - quantile(vec(c.posterior.fg), 0.16))