# PSR J0740+6620: literature relevant to the NICER fg/bg lightcurve–spectrum model

*Compiled 2026-12-18. BibTeX keys refer to `J0740.bib` in this directory. The **[this repo]** numbers come from `fg_rate_summary.jl` (run with `julia --project=. literature/fg_rate_summary.jl`).*
*Every number quoted from a paper has its source next to it. Numbers I computed
from this repo's posterior are marked **[this repo]**. Numbers I worked out on
the back of an envelope are marked **[estimate]**.*

---

## 0. TL;DR for this project

1. **No published paper gives a NICER-only, phase-averaged flux for J0740.** The
   pulsar's non-pulsed flux has always been pinned down with **XMM-Newton imaging**
   (three EPIC exposures, Oct–Nov 2019, about 200 source counts in total). Every NICER
   analysis treats the phase-independent part of the signal as one nuisance
   "background" per channel. That term mixes the instrumental background, the sky
   background, field sources and the star's own unpulsed flux.
2. **The pulsar is a tiny fraction of the NICER counts.** Wolff+21 quote
   ~0.01 c/s from the pulsar (0.5–3 keV, scaled from XMM MOS1) against a filtered
   total of 0.6–1.0 c/s. Salmi+24 find a source/total count ratio of about 4–7%
   in PI [30,150) from the joint NICER+XMM fit.
3. **The published NICER pulse profile** has two broad peaks about 0.4 apart in
   phase, close to the radio pulse (Wolff+21; Pétri+25 put the X-ray peaks at
   phase about 0.51 and 0.91 in the 3PC radio convention). It is fit with 32 phase
   bins in about 0.3–1.2 or 0.3–1.5 keV. Most of the signal is below about 1.2 keV,
   and nothing pulsed is detected above about 2.5 keV.
4. **Comparison with the current posterior** (`data/J0740_trace.nc`: 8 spectral
   B-splines, 4 harmonics, all 6342 GTIs, 3.99 Ms) **[this repo]**:

   > **Correction (2026-12-19): pulsed amplitudes in this trace are 4× too large.**
   > `compute_r` had a bug: Tullio summed the whole expression over the Fourier
   > index, so the constant terms (bg and fg const) were multiplied by
   > `n_fourier` in the per-event rate, though not in the expected counts. The
   > likelihood is then exactly that of a correct model with the pulsed part
   > divided by `n_fourier`. So every *pulsed amplitude* from that trace must be
   > divided by 4. The pulsed rows below are corrected. Shape-only quantities are
   > unaffected: the blackbody temperatures in Sec. 0b, `p_of_zero`, and the
   > per-coefficient heatmap. The constant-foreground and background numbers are
   > also unaffected. The bug is fixed in the pulsed-only model.

   | quantity (PI 25–300, 0.25–3 keV) | posterior median [16%, 84%] |
   |---|---|
   | total event rate | 0.937 c/s (3,738,805 events / 3.992 Ms) |
   | mean background (`bg`) rate | 0.700 [0.697, 0.703] c/s |
   | **constant foreground** count rate | **0.236 [0.233, 0.240] c/s** (25% of total) |
   | pulsed count rate (mean of lightcurve above its minimum) | **≈ 0.012 [0.011, 0.013] c/s** (≈ 1.3% of total; raw trace value 0.048, ÷ 4) |
   | harmonic amplitudes, k = 1..4 (c/s) | ≈ 0.005, 0.008, 0.002, 0.001 (raw ÷ 4) |
   | count-rate modulation of the constant foreground, (max−min)/(max+min) | ≈ 0.05 (raw 0.19, ÷ 4 to first order) |
   | const-fg photon flux, 0.3–1.5 keV | 1.54e-4 ph cm⁻² s⁻¹ |
   | const-fg energy flux, 0.5–2 keV | 1.64e-13 erg cm⁻² s⁻¹ |
   | const-fg energy flux, 0.2–3.1 keV | 3.49e-13 erg cm⁻² s⁻¹ |

   * The **pulsed** rate (about 1.3% of all counts) compared with the published
     *source* fraction (about 4–7%; Salmi+24, Sec. 3, in PI [30,150)) suggests that
     roughly 20–30% of the star's counts are pulsed, and the rest is unpulsed stellar
     flux. That is plausible for a broad two-spot profile.
   * The **constant foreground is about 3–6× larger than the pulsar's
     phase-averaged count rate.** It is 25% of all counts, against a published
     source fraction of 4–7% (Salmi+24), so the star is roughly 15–30% of the
     constant foreground. *Correction (2026-12-18): an earlier version of this note
     said "4–20×", based on a stellar flux bound set without reference to these
     count fractions.* Near the 0.5–0.7 keV bump the star is a significant fraction
     of the mean (see Sec. 0b). The `fg_coeff_const` term is "everything that is
     constant in time and passes through the X-ray concentrators":
     - **Diffuse sky background.** This is the main contributor. NICER's field of
       view has a radius of about 3.1′, an area of about 30 arcmin² ≈ 8e-3 deg².
       The 0.5–2 keV cosmic X-ray background alone is about
       7.5e-12 erg cm⁻² s⁻¹ deg⁻² (Hickox & Markevitch 2006), or roughly
       6e-14 erg cm⁻² s⁻¹ in the field of view **[estimate]**. The Galactic
       foreground (Local Hot Bubble and halo, about 0.1–0.3 keV thermal) adds a
       comparable or larger amount below 1 keV. That is about what the
       0.5–2 keV `fg_coeff_const` shows (1.6e-13), and it explains why the
       constant-foreground photon flux is weighted toward soft energies (about 79%
       of the 0.2–3.1 keV photons are below 1 keV).
     - **Field sources.** The AGN SDSS J074115.14+662234.9 lies 3.57′ from the
       pulsar, at about 21% vignetting. Wolff+21 put its contribution at about 0.6–0.7
       of the pulsar's count rate.
     - **The star's unpulsed flux.**
     - **Anything in the instrumental background that is constant across GTIs.**
       The model separates fg from bg only by (i) the ARF-vs-RMF-only spectral
       response, and (ii) the fact that the bg population varies from GTI to GTI.
       A floor that every GTI shares is not identifiable as bg. The ARF's changes
       from GTI to GTI do **not** break this degeneracy: see Sec. 0a.

     So **the phase-averaged foreground spectrum is not a measurement of the
     pulsar.** To isolate the star, the model needs a sky-background and
     field-source component, constrained by XMM (as in Riley+21, Miller+21 and
     Salmi+24) or by the sky component of SCORPEON. The *pulsed* foreground has no
     such contamination, and that is where the method's gain is clearest.
   * The notebook's "fractional variability" plot normalised by the
     constant-foreground *photon* flux, which is dominated by soft diffuse photons.
     After the ÷ 4 correction it shows about ±1%. In count-rate units the modulation
     is about 5% (max−min)/(max+min) of the constant foreground. Against the star
     alone it would be several times larger. That plot was removed with the
     pulsed-only model.
5. **The data set here is bigger than anything published.** It covers MET
   1.49e8–3.58e8, or **2018-09-21 to about 2025-05**, with 3.99 Ms in 6342 GTIs.
   For comparison: Riley+21/Miller+21 used 1.60 Ms (to 2020-04); Salmi+24/Dittmann+24
   used 2.73 Ms (to 2022-04); Pétri+25 used data through 2024-08 for the profile only.
   This data set includes the **NICER optical light-leak era (from May 2023)**,
   which adds strongly variable soft background below about 0.5 keV. The per-GTI
   MVN background is well suited to that, but the light leak will make some GTIs
   extremely background-dominated at low PI.
6. **No variability of the pulsar itself is reported anywhere.** MSP thermal
   emission is assumed steady. The NICER MSP papers test this only for the bright
   targets (Bogdanov+19a; Guillot+19). The literature treats time variability
   entirely as background (space weather, COR_SAX, Kp, undershoot/optical loading,
   overshoot) and handles it by *filtering* GTIs, not by modelling it. This
   project's hierarchical per-GTI background is a real methodological departure.

---

## 0a. Does ARF "dithering" keep diffuse sky out of the constant foreground? (No.)

*Checked 2026-12-18 with `arf_dithering_check.jl`, which runs from the repo root
with `julia --project=. literature/arf_dithering_check.jl`.*

**The hope.** The foreground is multiplied by each GTI's ARF and the background is
not. Any sky flux that does not move up and down with the pulsar's changing
effective area should therefore end up in the per-GTI background. The constant
foreground would keep only flux that scales like an on-axis point source.

**Finding 1: the ARF variation is pure normalization.** This is from
`data/J0740_merged_arf.h5`, with 660 time bins, weighted by exposure over the 6342
GTIs:

* The ARF varies by **4.6% rms**, with a 1–99% range of **0.78–1.04** of the mean.
  This is *identical* at 0.3, 0.5, 1.0, 1.5 and 2.5 keV.
* The shape ratios A(1.5)/A(0.5) and A(0.3)/A(1.0) have **exactly zero rms**.
* The values fall on discrete steps: 26% of the exposure is at 1.04× the mean,
  with further clusters near 1.00, 0.98, 0.97 and 0.94.

This is a change in the number of active FPMs, not off-axis vignetting. Real
vignetting depends on energy. It is also nearly flat within about 1′ of the axis
(0.90 at 2′; Wolff+21 Fig. 2). Turning an FPM off scales diffuse sky, the field
AGN and the particle background just as it scales the pulsar. **The sky "moves" with
this ARF, so it gives no leverage to separate sky from star.**

**Finding 2: even real dithering would be too weak.** The constraint on the
constant foreground F from area changes alone is roughly

  σ_F / F ≈ σ_bg / (f · δ · √N),

where:

* σ_bg is the log scatter of the background between GTIs. The posterior
  `sigma_log_bg` is about 0.85–1.5 across the spectral bins.
* f is the foreground fraction of the rate, about 0.25–0.5.
* δ is the area variation, about 0.05.
* N is the number of GTIs, about 4500–6300.

This gives **σ_F/F of order 0.5–1.5**. Telling 0.24 c/s of sky apart from about
0.01–0.02 c/s of pulsar needs about 5%, so this is short by more than a factor of 10.

**Empirical check.** I regressed log(count rate, PI 25–300) on log(expected
constant-fg rate) for GTIs with T > 200 s and more than 20 counts:

| subset | N | slope | residual log scatter |
|---|---|---|---|
| all | 4470 | −0.95 ± 0.15 | 0.56 |
| lowest-rate third (about 0.4 c/s) | 1490 | 0.10 ± 0.07 | 0.17 |
| highest-rate third | 1490 | −0.27 ± 0.25 | 0.55 |

* The negative slope overall means the area changes are **confounded** with the
  background state: FPMs tend to be off when the background is bad.
* In the quiet third, if 0.236 c/s scaled with area and the background did not,
  you would expect a slope of about 0.6. The fitted slope is 0.10 ± 0.07.
* So the data show no large component tracking the area. Don't over-read this,
  given the confounding.

**So where does the 1.4% posterior precision on `fg_coeff_const` come from?** From
the **log-normal background population**. A log-normal cannot produce a hard
additive floor that every GTI shares, so the floor is assigned to the foreground.
This is the same floor that `notebooks/J0740.ipynb` cell 93 looks at. Diffuse sky
is exactly such a floor. The identification is model-driven: it is real, but it
cannot distinguish sky from star.

**To-do:**

1. **Diagnostic.** Refit with a time-averaged ARF, scaled only by the FPM count.
   If the fg posterior barely moves, the ARF changes were contributing nothing.
2. **Fix.** Add an explicit sky component. It would pass through the ARF but have
   a fixed or tightly-priored spectral shape: SCORPEON's sky template, or CXB plus
   the Galactic foreground (Local Hot Bubble and halo) plus the AGN power law. It
   would also scale with FPM count. Alternatively, or as well, add the three XMM
   EPIC phase-averaged spectra as a second likelihood term, as in Riley+21,
   Miller+21 and Salmi+24. Either one gives the star's unpulsed flux a handle that
   the floor cannot.
3. **Weak option.** Regenerate per-GTI ARFs with the real pointing offsets. This
   would add some energy-dependent leverage, but it is small for J0740's small
   offsets.

The **pulsed** components are not affected by any of this.

---

## 0b. Blackbody temperatures of the foreground spectral features

*Checked 2026-12-18 on the current posterior (8 B-splines, 4 harmonics) with
`foreground_kT_fits.jl`. The fit model is E dN/dE ∝ E³/(e^{E/kT} − 1) ·
exp(−N_H σ(E)), with σ ≈ 2.4e-22 E^(−8/3) cm². It is fitted to each posterior draw
on a log-energy grid.*

**Read these as hardness ratios, not spectral fits.** There are only 8 cubic
B-splines, with knots at 0.20, 0.35, 0.60, 1.04, 1.79 and 3.1 keV, so the bump is
spanned by about three coefficients. The error bars below are statistical within
the spline model only.

| feature | band fitted | peak of E dN/dE | kT_BB, N_H = 0 | kT_BB, N_H = 1.15e20 | kT_BB, N_H = 4.5e20 |
|---|---|---|---|---|---|
| pulsed, Fourier 1 | 0.3–1.5 keV | 0.53 (0.50–0.62) keV | 0.204 ± 0.013 | 0.188 ± 0.011 | 0.154 (poor fit) |
| pulsed, Fourier 2 | 0.3–1.5 keV | 0.63 (0.56–0.68) keV | 0.209 ± 0.012 | 0.192 ± 0.010 | 0.156 (poor fit) |
| pulsed, √(F1² + F2²) | 0.3–1.5 keV | 0.58 (0.54–0.65) keV | 0.207 ± 0.009 | **0.191 ± 0.008** | 0.155 (poor fit) |
| mean, 0.5 keV bump | 0.36–0.9 keV | 0.48 keV | 0.150 | 0.137 | 0.109 |
| mean, rise below 0.3 keV | 0.20–0.31 keV | — | 0.030 | 0.022 | 0.012 |

**Pulsed spectrum.** The blackbody temperature is **kT_BB ≈ 0.19–0.21 keV**, and the
residuals are about 0.07–0.1 dex. A blackbody peaks in E dN/dE at 2.82 kT, which
gives the same answer.

* **N_H.** With N_H = 4.5e20 cm⁻² (the dispersion-measure value used by Wolff+21) the
  fits are poor: residuals of about 0.35–0.4 dex. The data prefer N_H ≲ 1e20,
  in line with the X-ray posteriors of Salmi+24 (1.15e20) and Dittmann+24 (0.95e20).
* **Literature comparison.** Wolff+21 *assumed* a blackbody with kT = 0.2 keV.
  The atmosphere fits give log₁₀T ≈ 6.0–6.02 at the surface, which is
  kT_local ≈ 0.086–0.09 keV. With M = 2.07 M☉ and R = 12.5 km, 1 + z ≈ 1.40, so
  kT_∞ ≈ 0.062 keV. My blackbody value is about 3× that.
* **Why the factor of 3 is plausible.** Hydrogen atmospheres have blackbody colour
  temperatures about 1.5–2× their effective temperatures. The *pulsed* spectrum is
  also harder than the phase-averaged one, because beaming and Doppler effects
  increase the modulation at higher energies.

**Mean bump (0.48 keV peak, kT_BB ≈ 0.14–0.15 keV).** This is softer than the
pulsed bump, so it is not purely stellar. The likely contributors are:

* **the star's unpulsed emission**, which should have roughly the pulsed shape;
* **the Galactic-halo/hot-ISM thermal sky**, a kT ≈ 0.2 keV plasma whose 0.5–0.7 keV
  emission is dominated by the O VII 0.57 keV and O VIII 0.65 keV lines;
* **a soft tail of the CXB and the AGN.**

At 0.6 keV the mean is about 1.4e-4 and √(F1² + F2²) is about 0.9e-5 (in E dN/dE,
cts s⁻¹ cm⁻²; the plotted 3.6e-5 divided by 4, per the correction in Sec. 0). If
about 20–30% of the star's counts are pulsed (Sec. 0), the unpulsed star is roughly
3–4× the pulsed amplitude: about 20–25% of the mean at the bump. The bump therefore plausibly contains
a significant (but minority) share of stellar unpulsed flux, on top of O VII/O VIII
sky emission. The two can't
be separated without a sky template or the XMM data (Sec. 0a, item 2). The O K-edge
in the instrument response (0.54 keV) is nearby, so response systematics there are
also possible.

**Rise below 0.3 keV (formal kT ≈ 0.02–0.03 keV): don't read this physically.**

* **The ARF falls steeply below 0.3 keV** (414 cm² at 0.3 keV against 1613 cm² at
  1 keV). Any count-rate floor that every GTI shares shows up as a large *photon*
  flux there. Optical-loading and light-leak noise, which is concentrated below
  about 0.3–0.4 keV and is present in all GTIs to some degree, is exactly that kind
  of floor.
* **The lowest B-spline is at the boundary.** The PI cut is at 0.25 keV, so it is
  constrained only through RMF redistribution.
* **The dip at 0.33 keV is next to the C K-edge** at 0.284 keV, where NICER's
  calibration is poor. The radius papers drop PI < 30 for this reason.
* **Physically,** the soft sky there is the Local Hot Bubble: a kT ≈ 0.1 keV plasma
  that is line-dominated below 0.3 keV, not a 0.03 keV blackbody.

**Notebook plot caveat (fixed 2026-12-18; the cell is now `In[55]` and computes
the amplitude at each energy).** The old version of the "RMS" curves (`In[48]`) summed the
per-basis amplitudes √(c_i² + s_i²) across B-splines. That is not the amplitude at
each energy. For k = 1 and 2 it agrees with the true per-energy amplitude to within
2% at 0.6 keV. For k = 3 and 4 it was about 1.8× too high, because those harmonics
are noise-dominated and their phases vary between basis functions, so incoherent
summing inflated them. The fixed cell removes that inflation.

A smaller, irreducible floor remains, and it is not an error. |A_k(E)| cannot be
negative. When C_k and S_k are both consistent with zero, with spread σ, its
posterior is roughly Rayleigh, with median ≈ 1.18σ, not zero. The F3 and F4
curves therefore show "how large an amplitude the data and the hierarchical
`sigma_fg` prior still allow", not a detection. To test for detection, use the
existing `p_of_zero` check on (C_k, S_k) jointly, or plot C_k(E) and S_k(E)
directly.

---

## 1. Source basics

| | value | source |
|---|---|---|
| Spin period | 2.89 ms (346.5 Hz) | Cromartie+20 |
| Mass | 2.14 (+0.10/−0.09) M☉ | Cromartie+20 (Shapiro delay) |
| Mass (updated) | **2.08 ± 0.07 M☉** (2.08 −0.069/+0.072) | Fonseca+21 |
| Inclination | 87.5° ± 0.17° | Fonseca+21 (via Miller+21) |
| Distance | **1.136 (−0.152/+0.174) kpc** (timing parallax) | Fonseca+21 (via Dittmann+24 Table 1) |
| N_H (DM-based) | 4.5e20 cm⁻² (used by Wolff+21 for count-rate prediction) | Wolff+21 Sec. 4, from He+13 |
| N_H (X-ray posterior) | 1.15 (+1.50/−0.82)e20 cm⁻² | Salmi+24 Table 1 |
| N_H (X-ray posterior) | median 0.95e20 cm⁻² | Dittmann+24 (joint NICER+XMM) |
| Distance (posterior) | 1.20 (+0.17/−0.15) kpc | Salmi+24 |

---

## 2. Phase-averaged flux and spectrum (the non-pulsed part)

### What is known

* **XMM-Newton is the only flux reference.** Three DDT observations were made:
  0851181601 (2019-10-26), 0851181401 (2019-10-28) and 0851181501 (2019-11-01), all
  EPIC Full Frame with the Thin filter. Usable exposure after flare screening was
  pn 6.8 ks, MOS1 18.0 ks and MOS2 18.7 ks (Riley+21 Sec. 2.1.2; Miller+21 Sec. 2.1).
  Wolff+21 Table 3 lists the per-observation exposures. Source region: 25″ circle.
  Background: blank-sky files at the same detector position, rescaled.
  * Counts used in the spectral fits: **pn 94, MOS1 59, MOS2 67** (Miller+21
    Sec. 4.5). The blank-sky background is about 20–30% of the XMM source-region
    rate (Miller+21).
  * Analysis channels: pn 57–299, MOS 20–99 (Miller+21; Dittmann+24; Salmi+24).
* **Wolff+21 (Sec. 4)** gives the only explicit *phase-averaged rate*. The XMM MOS1
  0.5–3 keV source rate is about 0.021 c/s (eregionanalyse). With a blackbody of
  kT = 0.2 keV and N_H = 4.5e20, that converts to **about 0.011 c/s in NICER
  (0.5–3 keV)**. Wolff+21 do **not** publish a fitted XMM spectrum or an
  erg cm⁻² s⁻¹ flux for J0740.
* **Spectral shape.** All radius papers fit hydrogen-atmosphere hot spots (NSX,
  fully or partially ionised H). Posterior temperatures:
  * log₁₀T ≈ 5.99 (−0.06/+0.05) per spot (Riley+21)
  * log₁₀T_p = 6.022, log₁₀T_s = 6.025 (±0.04) (Salmi+24)
  * kT_eff ≈ 0.095 keV (Dittmann+24, via the agent summary of their tables)

  This is very soft. Most stellar counts fall in 0.3–1.2 keV, and Wolff+21 find
  no emission (pulsed or non-thermal) above about 2.5 keV. A 0.2–0.3 keV stellar
  component is expected but sits where NICER calibration is poor. Every radius
  paper drops PI < 30.
* **The joint fits do not report an "XMM flux".** The posterior hot-spot
  temperature, area and distance imply one, but none of Riley+21, Miller+21,
  Salmi+22/24 or Dittmann+24 tabulate a phase-averaged stellar flux or count rate.
  Salmi+24 report it only indirectly, as the source/total NICER count fraction:
  * NICER-only: 5–10%, about 7% at maximum likelihood.
  * Joint: about 5.5% at maximum likelihood, 4–7% for the bulk of samples.
  * The fraction fell from 8.5–17% with the 2021 data. Salmi+24 attribute that to
    different filtering.

  Miller+21 state that NICER counts from J0740 "are dominated by sources unassociated
  with the pulsar", and that the NICER rate is about 5% of J0030's.
* **Field sources (Wolff+21 Sec. 2.1, 4, Fig. 2):**
  * AGN SDSS J074115.14+662234.9 at 3.57′ NE, about 21% NICER vignetting, power law
    with Γ ≈ 2.7, NICER rate about 3.1e-2 c/s on axis. Its contribution when NICER
    points at the pulsar is about 0.6–0.7 of the pulsar rate. The paper is
    internally inconsistent on the exact factor.
  * A second SDSS source sits within 3″ of the AGN and is unresolved by XMM.
  * Vignetting falls from 0.90 at 2′ to 0.11 at 4′.

  Salmi+22 note that this AGN is *not* included in the 3C50 background estimate.

### Background estimates used in the NICER papers

* **3C50** (Remillard+22) is an empirical library model built on three parameters
  (IBG, HREJ, NZ), using blank-sky fields. The blank-sky fields mean the diffuse sky
  background is already included in the 3C50 prediction. Salmi+22 turned it into
  per-channel bounds:
  * Bounds of B − n_l·σ and B + n_u·σ, with (n_l, n_u) ∈ {(3, ∞), (3, 3), (2, 3)}.
  * σ is dominated by a systematic of about 2% of the average background.
  * Band rates of 0.42, 0.12 and 0.24 c/s, with 1σ of 0.018, 0.007 and 0.010
    (from a summarised part of the paper; check the PDF).
  * Large GTI-level filtering is needed to stay inside the library: nz < 220,
    ibg < 0.2, |hbg_net| < 0.05, and so on. After all cuts **only about 56% of the
    exposure survives**.

  Miller+21 found the inferred non-stellar counts **match 3C50 above about PI 80 and
  exceed it at lower energies**, and they attribute the excess to field sources. This
  is directly comparable to the `fg_coeff_const` spectrum here.
* **Space Weather** model (Gendreau): based on COR_SAX and Kp, from blank-sky
  spectra. Salmi+22 use 0.9× SW as a lower bound. The bound needed Savitzky–Golay
  smoothing because of a spike at PI 87.
* **SCORPEON** (Markwardt, HEASARC) is a template model that is fitted together
  with the source. It has explicit *sky* components (CXB, Local Hot Bubble, Galactic
  halo, and so on) alongside the particle and optical-loading terms. It is the natural
  external prior for splitting this repo's `fg_coeff_const` into sky and star. I
  found no J0740 paper that uses it.
* **The radius depends on the background.** Salmi+22 show it scales with the
  assumed unpulsed level. Raising the lower bound on the background lowers the
  star's unpulsed component, and the radius goes up. With no constraint,
  R ≈ 11.3 km; with 0.95× SW, R ≈ 13.5 km. Holt+26 show, on synthetic NICER+XMM
  data, that mis-specified unmodulated background priors bias R by up to about 1σ
  even when the background is underestimated by more than 5×, and that the Bayesian
  evidence picks the correct background model. **A better-determined unpulsed
  stellar flux, which is this project's goal, is exactly what the radius
  measurements need.**

---

## 3. NICER pulse profile measurements

| paper | NICER data | band / channels | profile treatment | profile result |
|---|---|---|---|---|
| **Wolff+21** (detection) | 2018-09-21 → 2020-04-17. 1867.5 ks raw, about 1646 ks filtered (Table 1). 51 FPMs. COR_SAX > 2, Kp < 5, Sun angle > 80° | 0.31–1.18 keV after GTI sorting | Guillot+19 GTI sorting: add GTIs from lowest to highest rate while significance rises | Z²₂ = 251 (15.4σ, 574,405 events). After sorting, 15.5σ with 521,004 events. Broad double peak about 0.4 apart, aligned with radio. Total rate 0.6–1.0 c/s; pulsar about 0.01 c/s, "a few %" |
| **Riley+21** | 1.6027 Ms, same span. All 52 FPMs except 34 | PI [30,150) | 32 phase bins. Free per-channel background U(0, 𝒰). Joint XMM fit. NICER/XMM cross-calibration about ±10% | R = 12.39 (+1.30/−0.98) km, M = 2.072 M☉. Two hot spots |
| **Miller+21** | 1.6027 Ms, 215 ObsIDs, 7334 GTIs, 521,004 events | PI 30–123 (0.3–1.23 keV) | 32 bins. Per-channel phase-independent background, marginalised analytically. XMM calibration factor flat in 0.9–1.1 | R = 13.7 (+2.6/−1.5) km. Bolometric waveform χ²/dof = 21.85/18. Non-stellar counts exceed 3C50 below about PI 80 |
| **Salmi+22** | W21 set (628,280 counts) vs. 3C50-filtered set (1.556 Ms, 594,709 counts) | PI [30,150) | Background bounded by 3C50 or SW | 3C50-3X+XMM: R = 12.90 (+1.25/−0.97) km. Pulse profile split into 8 time chunks of about 214 ks (summary; check) |
| **Salmi+24** | 2018-09-21 → 2022-04-21, 2.7338 Ms. COR_SAX < 2 rejected. Undershoot ≤ 100 cps (chosen by Z²₂). 2 s bins > 6 cps removed. FPM 14 filtered. No Sun-angle cut, no GTI sorting | PI [30,150) | 32 bins. Joint XMM. Calibration 10% shared + 3% per telescope | R = 12.49 (+1.28/−0.88) km. Source fraction 4–7%. About 8 Ms needed for ±5% in R |
| **Dittmann+24** | Same 2.7338 Ms (xti20210707, HEASoft 6.30.1). Undershoot ≤ 100 cps. No GTI sorting (they argue sorting could bias R by up to about 10%; in practice under 1%) | PI 30–123 | 32 bins. Per-channel background marginalised. Joint XMM | R = 12.92 (+2.09/−1.13) km. Peaks about 0.4 apart. Spot separation Δφ ≈ 0.55 cycles |
| **Pétri+25** (geometry) | 2018-09-21 → 2024-08-31 (ObsIDs up to 7031020525). NICERDAS v13, CALDB 20240206. COR_SAX > 1.5, Kp < 5, overshoot < 1.5, median undershoot < 100. Intervals with > 1 c/s in 2–10 keV removed | 0.3–1.5 keV, 32 bins | Profile only, combined with radio and γ-ray (3PC ephemeris, PINT) | X-ray peaks at phase about 0.51 and 0.91 (30% centres 0.53, 0.93), slightly *before* the radio peak centres. Favours an off-centred double-dipole field |
| Sampler cross-comparison (arXiv:2502.13682), new pulse-profile-code validation (arXiv:2502.09147), EOS-informed pulse-profile modelling (arXiv:2510.27619); authors not checked | Salmi+24 data set | — | Methods papers | No new profile measurement |

**Data/archives:** the Riley+21/Salmi+24 event lists and inference products are on
Zenodo (linked from those papers). They would allow a like-for-like check of the
2018–2022 subset against this repo's file.

### Features of the published analyses this project improves on

* **They all fold all GTIs together with a single, phase-independent "background"
  per channel.** None weights GTIs by their individual background level. The
  closest attempts are the hard GTI selection (Guillot+19 sorting, the 3C50 library
  cuts, undershoot/overshoot/COR_SAX thresholds), which throw away about 10–45% of
  the exposure. The per-GTI MVN background here keeps all 3.99 Ms and lets
  low-background GTIs dominate the pulsed signal. That is the information argument
  of `notebooks/Benefits.ipynb`.
* **They bin the data**: 32 phase bins × about 100–120 PI channels. This repo uses an
  unbinned Poisson likelihood in time, phase and PI, with a smooth spline spectrum
  and Fourier phase dependence. Salmi+24's harmonic content (two peaks 0.4–0.55
  cycles apart) needs at least the first 2–3 harmonics. The k = 2 amplitude here
  (about 0.008 c/s after the ÷ 4 correction) exceeds k = 1 (about 0.005 c/s), which matches a double-peaked profile with
  near-half-cycle separation. The repo's own `p_of_zero` test finds k = 1, 2
  required and k = 3 marginal.
* **The energy range is wider here (PI 25–300 vs. 30–123/150).** Above about 1.5 keV
  the star contributes almost nothing, so that range mainly constrains the
  background spectrum and the sky/AGN component. Below PI 30 the published
  analyses distrust calibration. The fit in the 0.25–0.3 keV range is worth checking
  against the light-leak-era optical loading.

---

## 4. Variability

* **Pulsar:** no reported flux or profile variability. Wolff+21 argue the effective
  area is constant because 51/52 FPMs are used throughout, and they avoid data after
  the August 2020 detector maintenance. Salmi+22 split the 3C50 set into 8 roughly
  214 ks chunks (summary; check the PDF). MSP thermal emission is assumed steady.
  The bright NICER MSPs were checked for long-term flux and timing anomalies and
  none were found (Bogdanov+19a; Guillot+19; Deneva+19 on timing stability).
* **Background:** this is where all the variability is. It is driven by:
  * the cut-off rigidity COR_SAX and the Kp index (charged particles);
  * undershoot rate (optical loading, up to about 0.4 keV, worst at low Sun angle);
  * overshoot rate;
  * the NICER **light leak** (from May 2023; partially mitigated by the January 2025
    EVA patch), which adds strong day-side soft background;
  * the ISS orbit day/night cycle.

  The 3C50 systematic floor is about 2% of the mean background (Salmi+22). Holt+26
  show radius estimates are robust at the ~1σ level to large background-prior
  errors. **No J0740 paper models the background hierarchically across GTIs**, as
  far as I could find.

---

## 5. Suggested next steps for this project (from the literature)

1. **Split `fg_coeff_const` into a sky/field part and a stellar part.** ARF
   dithering will not do this for you (Sec. 0a). Options:
   * Add a fixed-shape (or SCORPEON-template) sky component and an AGN power-law
     component, both passed through the ARF and RMF.
   * Add a phase-averaged XMM likelihood term with the three EPIC spectra, as in
     Riley+21, Miller+21 and Salmi+24.
   * Without one of these, the phase-averaged "pulsar spectrum" will continue to
     equal the sky spectrum.
2. **Report results in the literature's units** so they can be compared directly:
   * NICER count rate in PI [30,150) and PI 30–123;
   * source/total fraction;
   * profile on 32 bins in 0.3–1.5 keV, with the 3PC phase convention, so it can be
     compared with Pétri+25's peak positions (0.51 and 0.91);
   * Z²ₙ-equivalent detection significance from the posterior harmonic amplitudes.
3. **Cross-check on the published 2018–2022 subset** (2.73 Ms, Zenodo). Does the
   per-GTI background reproduce Salmi+24's source fraction of about 4–7% and the
   Miller+21 excess over 3C50 below PI 80?
4. **Information gain.** Salmi+24 estimate about 8 Ms would be needed for ±5% in R
   with their method. If the hierarchical background raises the effective S/N of the
   pulsed signal, the Psaltis+14 scaling ΔR/R ∝ N^−½ (S/N)^−1 turns that directly into
   a radius-precision forecast.

---

## 6. Caveats on this summary

* Numbers were pulled from the arXiv / ar5iv versions of each paper. Items marked
  "(summary; check)" came from a condensed read of parts of a paper I could not
  fully retrieve verbatim. Check them against the published PDF before citing.
* The 3C50 band rates from Salmi+22 and the kT_eff from Dittmann+24 are in that
  category.
* Volume and page numbers in `J0740.bib` for Wolff+21, Riley+21 and Miller+21 (ApJL
  918, L26/L27/L28) and Salmi+24/Dittmann+24 (ApJ 974, 294/295) are from memory or
  search snippets. Verify them on ADS.
* The diffuse-sky estimate in Sec. 0 is an order-of-magnitude argument, not a fit.
