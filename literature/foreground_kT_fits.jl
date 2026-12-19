using PulsarLightcurveExtraction, NCDatasets, Statistics, LinearAlgebra
const PLE = PulsarLightcurveExtraction
root = "/Users/wfarr/Research/PulsarLightcurveExtraction"
ds = NCDataset(joinpath(root,"data","J0740_trace.nc")); post = ds.group["posterior"]
c0 = reshape(Array(post["fg_coeff_const"]), :, 8)'          # spec x draw
cc = Array(post["fg_coeffs_cos"]); ss = Array(post["fg_coeffs_sin"])   # draw,chain,spec,fourier
nf = size(cc,4); nd = size(c0,2)
CC = reshape(permutedims(cc,(3,4,1,2)), 8, nf, nd); SS = reshape(permutedims(ss,(3,4,1,2)), 8, nf, nd)
basis = PLE.construct_bspline_basis(0.2, 3.1, 8, 4)
println("knots: ", round.(exp.(range(log(0.2), log(3.1), length=6)), digits=3))
es = exp.(range(log(0.2), log(3.1), length=400))
Bm = hcat([basis[i].(es) .* es for i in 1:8]...)   # E dN/dE design
mean_spec = Bm * c0                                   # E x draw
ampk = [sqrt.((Bm*CC[:,k,:]).^2 .+ (Bm*SS[:,k,:]).^2) for k in 1:nf]   # true amplitude at each E
amp_nb = [Bm*sqrt.(CC[:,k,:].^2 .+ SS[:,k,:].^2) for k in 1:nf]       # notebook's version
p12 = sqrt.(ampk[1].^2 .+ ampk[2].^2)
q(x) = round.(quantile(x, [0.16,0.5,0.84]), sigdigits=3)
# peak energies (E dN/dE) in 0.3-2 keV
rng = (es .> 0.3) .& (es .< 2.0)
pk(S) = [es[rng][argmax(S[rng,d])] for d in 1:nd]
println("peak E [keV] of E dN/dE: mean(0.33-1.5) ", q([es[(es.>0.34).&(es.<1.5)][argmax(mean_spec[(es.>0.34).&(es.<1.5),d])] for d in 1:nd]),
        "  F1 ", q(pk(ampk[1])), "  F2 ", q(pk(ampk[2])), "  sqrt(F1^2+F2^2) ", q(pk(p12)))
println("median: notebook-amp / true-amp at 0.6 keV, k=1..4: ", [round(median(amp_nb[k][argmin(abs.(es.-0.6)),:] ./ ampk[k][argmin(abs.(es.-0.6)),:]),digits=2) for k in 1:nf])
# absorbed blackbody photon model in E dN/dE: K E^3/(exp(E/kT)-1) exp(-NH sigma(E)); sigma ~ 2.4e-22 E^-8/3 cm^2 (Morrison-McCammon-ish)
sig(E) = 2.4e-22 * E^(-8/3)
model(E, lK, kT, NH) = exp(lK) * E^3 / expm1(E/kT) * exp(-NH*sig(E))
const kTgrid = exp.(range(log(0.01), log(1.0), length=2000))
function fitbb(S, lo, hi, NH; kT0=0.15)
    m = (es .>= lo) .& (es .<= hi); x = es[m]; y = log.(max.(S[m], 1e-30))
    best = (Inf, 0.0)
    for kT in kTgrid
        sh = log.(model.(x, 0.0, kT, NH)); lK = mean(y .- sh)
        rss = sum((y .- sh .- lK).^2)
        rss < best[1] && (best = (rss, kT))
    end
    (best[2], sqrt(best[1]/length(x)))
end
for NH in (0.0, 1.15e20, 4.5e20)
    println("--- N_H = $NH")
    for (lab, S, lo, hi) in (("pulsed F1", ampk[1], 0.3, 1.5), ("pulsed F2", ampk[2], 0.3, 1.5), ("pulsed sqrt(F1²+F2²)", p12, 0.3, 1.5),
                             ("mean bump", mean_spec, 0.36, 0.9), ("mean low-E", mean_spec, 0.2, 0.31))
        r = [fitbb(S[:,d], lo, hi, NH) for d in 1:10:nd]
        println(rpad(lab,24), " kT [keV] ", q(first.(r)), "  rms log-resid ", round(median(last.(r)),digits=3))
    end
end
