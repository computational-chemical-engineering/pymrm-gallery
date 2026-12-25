# B2.2 Froment-Bischoff coke deactivation: parallel coke descends along the bed, consecutive coke ascends

**Catalog ID:** `B2.2` · **Section:** B · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S4`, `S5` · **Data tier:** 6 (the paper contains no
measurements; everything is reproduction, see below)

**In a fixed bed that loses activity by coke, coke made from the reactant is
thickest at the inlet and coke made from the product is thickest at the outlet;
when both form, coking uses little of the reactant, and coke slows both coking
reactions equally or not at all, the slope of the deposit shows which of the two
first-order coking reactions has the larger rate coefficient.**
Froment and Bischoff (1961) derived the two directions by coupling the rate of
coke formation to the gas composition along an isothermal plug-flow bed without
diffusion, and they tied the activity to the carbon on the catalyst instead of
to the time on stream. This page solves their three cases exactly,
meets the solutions with one pymrm bed, and measures what their hand
approximations cost: the approximation behind their consecutive curves is up to
29 % <!-- claim: ce_patch_relC_T10 --> low in carbon on the time range they plot. The mean carbon content against
time does not separate the routes: with the coking reaction deactivated as well,
coke from the reactant also gives the exponents that Voorhies and others
measured. Nothing here is compared with measured coke profiles.

Source: G. F. Froment & K. B. Bischoff, "Non-steady state behaviour of
fixed bed catalytic reactors due to catalyst fouling", *Chem. Eng. Sci.*
**16**(3-4) 189-201 (1961), doi:10.1016/0009-2509(61)80030-4.

Built from the 300 ppi CCITT-G4 scan of Part I; every numeral read from
cropped native-resolution renders (the text layer gives 800 °C where the page
prints 600 °C, and "0.88 to 058" where it prints 0.38 to 0.53). **Part II
(CES 17 (1962) 105) was not read**: no page image exists on disk, only
api-text of a class known to drop decimal points, and it contributes nothing.

## What the page shows

- **The exact solution of each of the three cases, met by one pymrm bed.** The
  closed forms (32)-(33) and (36)-(37) are verified symbolically and against
  the paper's own eq.-(29) ODE route. The consecutive case is computed as a
  scalar ODE: the paper's eq. (29) under its own substitution table (p. 196),
  which the paper uses only for the series (44). The pymrm finite-volume bed
  (van Leer TVD by `ConvFluxTVD`, each gas profile by `newton`, Heun in coking
  time) has a worst error in y of 1.7e-5 <!-- claim: ce_maxerr_y_n400 -->
  on 400 cells; PE and PH converge at second order, CE at orders rising, 1.73 to 1.93.
- **The paper's four approximations, each measured**: γ = 0 costs 0.29 % at
  the paper's own γ = 1e-3 and 5.9 % at its printed 0.02 bound; the
  series with four terms after -az is 22 % off at its claimed corner (the paper
  does not say whether it counts that one; without the fourth the error is
  68 % <!-- claim: ce_series3_relerr_x2_T2 -->); the large-η patch *under-counts
  carbon by a growing amount* (1.16 in αc by αbη = 10), so the printed
  Figs. 3(a) and 3(b) beyond αbη = 2 and the CE curves of Fig. 4 are low and the claim that the
  approximation "improves as η increases" is false in c; η ≈ t costs 2.2e-5 for
  the paper's own reactor.
- **A one-character typo in eq. (49) adjudicated** (αz printed where the
  integration of eq. (48) requires az; α/a = 4.2 m/d_p for the Appendix-2
  constants, about 10^3 for pellets of a few mm).
- **The Fig.-4 slope claims re-examined** with the exponent computed exactly.
  The limits of 1.0 at early times reproduce; the printed onsets of slope 0.5, at
  about 4 (CE) and about 10 (PH), do not (0.710 and 0.726 there; CE crosses 0.5
  once, near 13, with no plateau; 0.5 is PH's asymptote, reached far beyond 10).
  The low CE slope is that of the approximation (46)+(49), from which Fig. 4's CE
  curves beyond αbη = 2 were built: 0.54 <!-- claim: fig4_ce_chord_patch --> between 3.16 and 10, where the
  exact curve has 0.65 <!-- claim: fig4_ce_chord_exact -->.
- **The Voorhies comparison depends on whether the coking reaction is itself
  deactivated.** In the paper's parallel-exponential case it is not, and the
  exponent stays above 1; with both reactions deactivated, the option the paper
  names on p. 192 and does not solve, the exponent falls from
  0.92 <!-- claim: pe2_slope_T1 --> to 0.31 <!-- claim: pe2_slope_T316 -->
  between αbη = 1 and 31.6 (aL = 2) and passes all five quoted values, 0.70 at
  αbη = 3.9 <!-- claim: pe2_T_at_exponent_070 --> and 0.38 at
  18 <!-- claim: pe2_T_at_exponent_038 -->. The consecutive case passes them too,
  the lowest (0.38) only at αbη = 31.5; the paper's own curves stop at 10.
- **The profile diagnostic gets an amplitude** (assay error relative to the bed
  average, slope resolved at two sigma, αbη = 5, aL = 2). With two half-bed
  samples the ascending (consecutive) profile needs assays of about 21 %, and it
  fades only logarithmically (20 % is no longer enough from
  αbη = 7.8 <!-- claim: diag_ce_floor20_crossing_T -->). The descending profile
  of the parallel-exponential case needs 8.6 % <!-- claim: diag_sigma_max_pe_base -->
  assays when the bed is cut into two halves,
  11.5 % <!-- claim: diag_sigma_pe_3_sections --> with three equal sections and
  22 % <!-- claim: diag_sigma_pe_10_sections --> with ten sections and a straight
  line; it fades as 1/t with the exponential law and as 1/√t with the hyperbolic
  one. In this model c(0) = 0 in the consecutive case at every time, because pure
  feed carries no product and the pellets have no internal gradients; with
  diffusion limitation the inlet pellets coke as well.
- **Equal-weight mixed mechanisms cancel the profile** identically, while the
  average coke grows linearly in time (exponent 1), or as ln(1 + T/2), T = αbη,
  when the coking reaction is deactivated too. The balance itself is the paper's
  remark (p. 199) and is already in Voorhies (1945, p. 320).
- **The travelling hot spot in closed form**: x* = ln(e^T - 1) in the
  parallel-exponential case (speed 2 at the inlet, falling towards 1), and y = W/s for the hyperbolic
  case; the paper prints neither.

## Fit vs test

Nothing is fitted. The paper contains no measurements, so every agreement is
a reproduction of its mathematics or an internal-consistency check between
its printed statements, never a validation. The authors' own
order-of-magnitude constants (k₂°, α, K, their estimates from
ethylbenzene-dehydrogenation data whose origin the paper does not give) set the base ranges computed; some curves run further. The five quoted
Voorhies exponents are other papers' measurements, transcribed from this
paper alone and used only in the comparison the paper itself makes.

## Corrections

- 2026-12-25: said the large-η patch "under-counts carbon by the history term",
  the integral of y(η) - y(η'). That integral is 2.07 <!-- claim: ce_history_term_az2_T10 -->
  in αc at az = 2, αbη = 10 with the exact y; the deficit of 1.16 <!-- claim: ce_patch_dC_T10 -->
  also contains the effect of the patch's too low y.
- 2026-12-25: said "printed x and x^2 coefficients reproduced" for the series (30).
  The z^2 term of eq. (30) prints exp(-abη) with the a of γa where eq. (29) requires
  α, and the check uses α in that place.
- 2026-12-25: said "Cases the paper does not solve" include full γ and the full
  transient. The paper gives full γ as the series (30), for small z, and the full
  transient by η = t - z; only the coking reaction deactivated as well and the mixed source are
  named and not solved.
- 2026-12-25: said the slope of the deposit "shows which of the two first-order
  coking reactions has the larger rate coefficient" without a condition. It does if
  coking uses little of the reactant and coke slows both reactions equally or not at
  all; with only the parallel route deactivated, a bed with 30 % of the summed coking
  rate coefficients in the consecutive route (w = 0.3) descends at αbη = 5 and ascends
  at 20.
- 2026-12-25: said that with 10 % assays two half-bed samples do not resolve the
  descending profile at two sigma and three equal sections do. They show it in
  39 % <!-- claim: diag_pass_pe_2_sections_10pct --> and
  62 % <!-- claim: diag_pass_pe_3_sections_10pct --> of the experiments (normal errors, one-sided).
- 2026-12-25: said the zero-gradient and outflow outlets "leave the van Leer scheme
  first order on the whole profile". They make the last few cells first order; farther
  upstream the scheme stays second order.
- 2026-12-23: said every quoted Voorhies exponent is reachable by the consecutive
  mechanism and none by parallel-exponential, so that the data point away from
  the latter. True only when the coking reaction is not deactivated; with both
  reactions deactivated the parallel-exponential exponent passes all five.
- 2026-12-23: said the printed slope onsets of 0.5 are chord readings on a short
  graphical window, and that the paper half-says so. The CE slope is that of the
  approximation (46)+(49), from which Fig. 4's CE curves beyond αbη = 2 were
  built; for PH the printed curve itself has a slope of 0.7 to 0.8, and why the text says 0.5 is not known. The
  quoted sentence of the paper is about the accuracy of the experimental data.
- 2026-12-23: said the hot spot travels with unit speed. Its speed is
  e^T/(e^T - 1): 2 at the inlet, 1.14 <!-- claim: ridge_speed_outlet_aL2 --> at
  the outlet of a bed of aL = 2, and 1 only for large T.
- 2026-12-23: said the descending signature is already below a 10 %-assay
  detection floor, so that failing to see it rules out little. That holds for two
  half-bed samples only; with three equal sections and 10 % assays the slope passes two
  sigma in 62 % <!-- claim: diag_pass_pe_3_sections_10pct --> of the experiments at αbη = 5.
- 2026-12-23: the title said the coke profile names the fouling mechanism. Both
  routes may act together; the slope shows which has the larger rate coefficient,
  if coking uses little of the reactant and coke slows both coking reactions equally
  or not at all.
- 2026-12-23: said the consecutive inlet anchor c(0) = 0 never fades. It holds in
  this model only; with diffusion limitation in the pellets the inlet cokes too.
- 2026-12-23: said the parallel signature fades as 1/t. That is the exponential
  law; with the hyperbolic one it fades as 1/√t.
- 2026-12-23: defined the assay error as relative to each half's own carbon. The
  numbers are for an error relative to the bed average.
- 2026-12-23: said the scalar ODE of the consecutive case is not in the paper. It
  is the paper's eq. (29) under its own substitution table (p. 196); the paper
  does not print the ODE.
- 2026-12-23: said α/a is of order 10^2 for the Appendix-2 constants. It is
  4.2 m/d_p, about 10^3 for pellets of a few mm.
- 2026-12-23: linked the paper's sentence on an electronic computer to its closed
  forms. The sentence is about the energy balance; the closed forms come from
  simplified rate equations.
- 2026-12-23: said activity was correlated with time following Voorhies' law. That
  law is for the carbon content; the loss of conversion was correlated with time
  separately.
- 2026-12-23: said the locus of maximum rate travels down the bed, without the
  condition. That is the parallel-exponential case; in the consecutive and the
  parallel-hyperbolic case the maximum stays at the inlet. The paper says (p. 200)
  that it travels with the hyperbolic law too; its eqs. (36)-(37) do not give that.
- 2026-12-23: said the bed meets all three printed solutions at second order. It
  meets the exact solutions, CE at orders of 1.73 to 1.93; the printed CE
  solutions are approximations.
- 2026-12-23: said the balanced mixed source gives a smooth Voorhies curve. Its
  average coke grows linearly in time (exponent 1) when the coking reaction is not deactivated, outside the quoted
  range.
- 2026-12-23: said the four-term series is 22 % off at its claimed corner. That
  counts four terms after -az; with -az as the first term it is 68 %.
- 2026-12-23: called the ethylbenzene data the authors' own unpublished data. The
  paper does not say whose they are.
- 2026-11-02: said the distance-averaged coke at αbη = 5 is 4.553 and 4.063
  (PE, aL = 1 and 2), 1.313 and 1.883 (CE). These were read at the point of a
  240-point logarithmic time grid nearest 5, which is 5.049. At 5 they are
  4.505 <!-- claim: spacetime_pe_cbar_aL1_T5 -->, 4.015, 1.304 and
  1.871 <!-- claim: spacetime_ce_cbar_aL2_T5 -->; the signs of the space-time
  test are unchanged.
- 2026-11-02: said the ascending (consecutive) signature "never fades". Its
  half-bed contrast falls from 0.606 at αbη = 5 to
  0.214 <!-- claim: diag_halfcontrast_ce_T1e3 --> at 10^3; only the inlet
  value c(0) = 0 of this model is permanent. The same section said the signature survives assays of about
  22 % and drops below a 20 % floor "by t' ~ 20": the old text placed the crossing
  of the 20 % floor near t' = 20, but it is crossed at αbη = 7.8. The contrasts
  were averages over 400 nodes per half bed; that changes the assay needed at
  αbη = 5 from 21.5 % (shown as 22 %) to 21.4 %
  <!-- claim: diag_sigma_max_ce_base -->.
- 2026-11-02: said refining n alone at 720 coking steps gives order 1.93. That
  was an average over a ladder of 2.02, 2.08 and 1.69, whose last step met the
  time error of the 720 steps. With the time error cancelled (differences of outlet
  values between successive grids at 240 steps) the orders are 2.002 to 2.008.
- 2026-11-02: attributed the consecutive case's lower observed order (1.81) to
  the van Leer limiter. Unlimited second-order upwind gives lower orders
  still, and refining n alone gives the same errors; the largest error sits in
  the first cells, where the consecutive coke rises from zero, and the orders
  rise with refinement (1.93 from 400 to 800 cells).
- 2026-11-02: said the γ = 0 closure deviates by 5.87 % at the printed bound
  γ = 0.02, the largest over ten sampled times; the largest over the window,
  at αbη = 2.16, is 5.88 % <!-- claim: gamma_claim_dev_at_002 -->. And said
  the pymrm bed at γ = 0.02 agrees with the eq.-29 route to 1.1e-6, a
  comparison that interpolated the reference linearly onto the cells; at the
  cell centres the agreement is 1.3e-6 <!-- claim: pymrm_vs_eq29_gamma002 -->,
  the bed's discretisation error.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        the exact references, the paper's large-eta patch, the exact
                Voorhies exponent and profile contrast, and the pymrm bed
test_model.py   fast checks of model.py and two stored claims
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
data/           the printed Appendix-2 conditions and the paper's quantitative
                prose claims, each with a .meta.yaml provenance sidecar
```

Runtime: about 3 minutes end to end.
