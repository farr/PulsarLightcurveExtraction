using LinearAlgebra, PulsarLightcurveExtraction, FITSIO, HDF5, NCDatasets, Statistics
const PLE = PulsarLightcurveExtraction
root = "/Users/wfarr/Research/PulsarLightcurveExtraction"
event_time, event_pi, seg_start, seg_stop = FITS(joinpath(root,"data","J0740_merged_phase_0.25-3keV.fits.gz"), "r") do f
    (read(f[2],"TIME"), read(f[2],"PI"), read(f[4],"START"), read(f[4],"STOP"))
end
arf_e_high, arf_e_low, arf_response, arf_start, arf_stop = h5open(joinpath(root,"data","J0740_merged_arf.h5"),"r") do f
    map(x->read(f,x), ("ENERG_HI","ENERG_LO","SPECRESP","START","STOP")) end
rmf_response = h5open(f->read(f,"MATRIX"), joinpath(root,"data","J0740_merged_rmf.h5"),"r")
ds = NCDataset(joinpath(root,"data","J0740_trace.nc"))
post = ds.group["posterior"]
println(keys(post))
fgc = Array(post["fg_coeff_const"]); println("fg_coeff_const size ", size(fgc), " dims ", dimnames(post["fg_coeff_const"]))
cc = Array(post["fg_coeffs_cos"]); ss = Array(post["fg_coeffs_sin"]); println("cos dims ", dimnames(post["fg_coeffs_cos"]), size(cc))
bg = Array(post["bg"]); println("bg dims ", dimnames(post["bg"]), size(bg))
n_spec = size(fgc, findfirst(==("spec"), dimnames(post["fg_coeff_const"])))
segs = haskey(post, "segment") ? Array(post["segment"]) : collect(1:length(seg_start))
println("n_spec=$n_spec nseg_trace=$(length(segs)) nseg_file=$(length(seg_start))")
e_min, e_max, spec_order, pi_min, pi_max = 0.2, 3.1, 4, 25, 300
fgb, bgb = PLE.construct_spline_spectral_bases(e_min, e_max, n_spec, spec_order, arf_e_low, arf_e_high, arf_response, rmf_response)
fg_exp, bg_exp = PLE.foreground_background_exposure(pi_min, pi_max, seg_start, seg_stop, arf_start, arf_stop, fgb, bgb)
T = sum(seg_stop .- seg_start)
nev = count(p -> pi_min <= p <= pi_max, event_pi)
println("Total exposure T = $(T) s; events in PI $pi_min-$pi_max: $nev; mean total rate = $(nev/T) c/s")
fgE = vec(sum(fg_exp, dims=2))  # cm^2 s per unit coefficient
basis = PLE.construct_bspline_basis(e_min, e_max, n_spec, spec_order)
function quadgk(f,a,b)
    es = range(a, b, length=20001)
    return ((sum(f.(es)) - 0.5*(f(a)+f(b)))*step(es), 0.0)
end
intB = [quadgk(e->basis[i](e), e_min, e_max)[1] for i in 1:n_spec]
intEB = [quadgk(e->e*basis[i](e), e_min, e_max)[1] for i in 1:n_spec]
# band integrals
band(i, a, b; w=e->1.0) = quadgk(e->w(e)*basis[i](e), a, b)[1]
dn = dimnames(post["fg_coeff_const"]); sd = findfirst(==("spec"), dn)
C = reshape(permutedims(fgc, (sd, setdiff(1:3, sd)...)), n_spec, :)  # n_spec x ndraw
q(x) = round.(quantile(x, [0.16, 0.5, 0.84]), sigdigits=4)
rate = vec(fgE' * C) ./ T
println("FG const NICER count rate (PI $pi_min-$pi_max) c/s: ", q(rate), "  fraction of total: ", q(rate ./ (nev/T)))
phot = vec(intB' * C); println("FG photon flux 0.2-3.1 keV ph/cm2/s: ", q(phot))
eflux = vec(intEB' * C) .* 1.602177e-9; println("FG energy flux 0.2-3.1 keV erg/cm2/s: ", q(eflux))
for (a,b) in ((0.3,1.5),(0.5,2.0),(0.3,3.0),(0.5,3.0),(0.2,1.0))
    ef = vec([band(i,a,b; w=e->e) for i in 1:n_spec]' * C) .* 1.602177e-9
    pf = vec([band(i,a,b) for i in 1:n_spec]' * C)
    println("  band $a-$b keV: photon flux ", q(pf), "  energy flux ", q(ef))
end
# pulsed rms in counts: amplitude of each harmonic in count-rate units

nd = size(C,2); nf = size(cc,4)
CC = reshape(permutedims(cc, (3,4,1,2)), n_spec, nf, :); SS = reshape(permutedims(ss, (3,4,1,2)), n_spec, nf, :)
phis = range(0,1,length=257)[1:end-1]
pf_minmax = zeros(nd); pf_rms = zeros(nd); amp = zeros(nf, nd); pulsed_rate = zeros(nd)
for d in 1:nd
    ck = [dot(fgE, CC[:,k,d]) for k in 1:nf] ./ T
    sk = [dot(fgE, SS[:,k,d]) for k in 1:nf] ./ T
    amp[:,d] = sqrt.(ck.^2 .+ sk.^2)
    lc = rate[d] .+ [sum(ck[k]*cos(2pi*k*p) + sk[k]*sin(2pi*k*p) for k in 1:nf) for p in phis]
    pf_minmax[d] = (maximum(lc)-minimum(lc))/(maximum(lc)+minimum(lc))
    pf_rms[d] = sqrt(sum(amp[:,d].^2)/2)/rate[d]
    pulsed_rate[d] = mean(lc .- minimum(lc))
end
println("count-rate harmonic amplitudes c/s (k=1..$nf): ", [q(amp[k,:]) for k in 1:nf])
println("pulsed count rate (mean above minimum) c/s: ", q(pulsed_rate))
println("pulsed fraction (max-min)/(max+min): ", q(pf_minmax), "  rms PF: ", q(pf_rms))
println("pulsed rate / total rate: ", q(pulsed_rate ./ (nev/T)))
bgrate = vec(sum(reshape(permutedims(bg,(3,4,1,2)), n_spec, length(seg_start), :) .* bg_exp, dims=(1,2))) ./ T
println("mean BG rate c/s: ", q(bgrate))
println("time span MET: ", extrema(seg_start), " ; segment length quantiles: ", quantile(seg_stop .- seg_start, [0.1,0.5,0.9]))

