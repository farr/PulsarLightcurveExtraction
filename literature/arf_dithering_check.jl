using LinearAlgebra, PulsarLightcurveExtraction, FITSIO, HDF5, NCDatasets, Statistics
const PLE = PulsarLightcurveExtraction
root = "/Users/wfarr/Research/PulsarLightcurveExtraction"
event_time, event_pi, seg_start, seg_stop = FITS(joinpath(root,"data","J0740_merged_phase_0.25-3keV.fits.gz"), "r") do f
    (read(f[2],"TIME"), read(f[2],"PI"), read(f[4],"START"), read(f[4],"STOP")) end
arf_e_high, arf_e_low, arf_e, arf_response, arf_start, arf_stop = h5open(joinpath(root,"data","J0740_merged_arf.h5"),"r") do f
    map(x->read(f,x), ("ENERG_HI","ENERG_LO","ENERGY","SPECRESP","START","STOP")) end
rmf_response = h5open(f->read(f,"MATRIX"), joinpath(root,"data","J0740_merged_rmf.h5"),"r")
T = seg_stop .- seg_start
nseg = length(T)
println("ARF time bins: ", size(arf_response), "; segments: $nseg")
abin = [searchsortedfirst(arf_stop, s) for s in seg_start]
wq(x, w) = (m = sum(w .* x)/sum(w); (m, sqrt(sum(w .* (x .- m).^2)/sum(w))))
for E in (0.3, 0.5, 1.0, 1.5, 2.5)
    k = argmin(abs.(arf_e .- E)); a = Float64.(arf_response[k, abin])
    m, s = wq(a, T); println("ARF@$(E) keV: exposure-weighted mean $(round(m,digits=1)) cm2, frac rms $(round(s/m, digits=4)), 1-99% range ", round.(quantile(a, [0.01,0.99]) ./ m, digits=3))
end
# Shape vs normalization: ratio ARF(1.5)/ARF(0.5) and ARF(0.3)/ARF(1.0)
k05 = argmin(abs.(arf_e .- 0.5)); k10 = argmin(abs.(arf_e .- 1.0)); k15 = argmin(abs.(arf_e .- 1.5)); k03 = argmin(abs.(arf_e .- 0.3))
for (lab, r) in (("A(1.5)/A(0.5)", arf_response[k15, abin] ./ arf_response[k05, abin]), ("A(0.3)/A(1.0)", arf_response[k03, abin] ./ arf_response[k10, abin]))
    m, s = wq(Float64.(r), T); println("shape ratio $lab: frac rms $(round(s/m, digits=4))")
end
# Normalization distribution at 1 keV: look for discreteness (FPM count changes ~1/52 steps)
a10 = Float64.(arf_response[k10, abin]); m10 = sum(T .* a10)/sum(T)
h = round.(a10 ./ m10, digits=3); cm = Dict{Float64,Float64}(); for (x,t) in zip(h,T); cm[x] = get(cm,x,0.0)+t; end
top = sort(collect(cm), by = x->-x[2])[1:min(12,end)]; println("most common A(1keV)/mean values (exposure fraction): ", [(x, round(t/sum(T),digits=3)) for (x,t) in top])

# --- Regression test: does the segment count rate track the expected fg rate as the area dithers?
ds = NCDataset(joinpath(root,"data","J0740_trace.nc")); post = ds.group["posterior"]
fgc = Array(post["fg_coeff_const"]); n_spec = size(fgc, 3)
Fmed = vec(median(reshape(fgc, :, n_spec), dims=1))
sig = Array(post["sigma_log_bg"]); println("sigma_log_bg posterior medians: ", round.(vec(median(reshape(sig,:,n_spec),dims=1)), digits=3))
fgb, bgb = PLE.construct_spline_spectral_bases(0.2, 3.1, n_spec, 4, arf_e_low, arf_e_high, arf_response, rmf_response)
fg_exp, bg_exp = PLE.foreground_background_exposure(25, 300, seg_start, seg_stop, arf_start, arf_stop, fgb, bgb)
r = vec(Fmed' * fg_exp) ./ T            # expected const-fg count rate in each segment (c/s)
segi = PLE.segment_indices(event_time, seg_start, seg_stop)
n = zeros(nseg); for (i,p) in zip(segi, event_pi); (25 <= p <= 300) && (n[i] += 1); end
y = n ./ T
rm_, rs = wq(r, T); println("expected fg rate: mean $(round(rm_,digits=4)) c/s, exposure-weighted frac rms $(round(rs/rm_,digits=4))")
ym, ys = wq(y, T); println("observed total rate: mean $(round(ym,digits=3)), exposure-weighted rms $(round(ys,digits=3)) c/s; median $(round(median(y),digits=3)), 10/90%: ", round.(quantile(y,[0.1,0.9]),digits=3))
# WLS y = a + beta * r, var_j = y_j/T_j + s2 ; iterate s2 from residuals
good = T .> 0
X = hcat(ones(nseg), r)
s2 = ys^2; β = zeros(2); C = zeros(2,2)
for it in 1:20
    global s2, β, C
    w = 1 ./ (max.(y,1e-3) ./ T .+ s2)
    W = Diagonal(w .* good)
    C = inv(X' * W * X); β = C * (X' * W * y)
    res = y .- X*β
    # method of moments for s2
    s2 = max(sum(good .* (res.^2 .- max.(y,1e-3)./T)) / sum(good), 1e-6)
end
println("WLS: intercept $(round(β[1],digits=4)), slope beta = $(round(β[2],digits=3)) ± $(round(sqrt(C[2,2]),digits=3)); intrinsic bg-rate scatter s = $(round(sqrt(s2),digits=3)) c/s")
println("=> dithering-only 1σ on const-fg rate: $(round(sqrt(C[2,2])*rm_, digits=3)) c/s  (posterior: 0.236 ± 0.003)")
# same but in log space proxy: restrict to low-bg segments (bottom half by rate)
lo = y .< median(y)
W = Diagonal((1 ./ (max.(y,1e-3)./T .+ s2)) .* lo); C2 = inv(X'*W*X); β2 = C2*(X'*W*y)
println("low-bg half only: slope $(round(β2[2],digits=3)) ± $(round(sqrt(C2[2,2]),digits=3))")

# Robust log-space check: does the *whole* count rate scale with the area normalization?
sel = (T .> 200) .& (n .> 20)
la = log.(r ./ mean(r)); ly = log.(y)
for (lab, m) in (("all", sel), ("lowest-rate third", sel .& (y .< quantile(y[sel], 1/3))), ("highest-rate third", sel .& (y .> quantile(y[sel], 2/3))))
    Xl = hcat(ones(count(m)), la[m]); b = Xl \ ly[m]; res = ly[m] .- Xl*b
    se = sqrt(sum(res.^2)/(count(m)-2) * inv(Xl'Xl)[2,2])
    println("log-rate vs log-area slope [$lab, N=$(count(m))]: $(round(b[2],digits=2)) ± $(round(se,digits=2)); resid log-scatter $(round(std(res),digits=2))")
end
println("N segments with T>200s & n>20: ", count(sel), "; area log-rms among them: ", round(std(la[sel]), digits=4))
