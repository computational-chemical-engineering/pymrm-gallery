# G1.3: Sáez and Carbonell (1985), trickle-flow holdup and pressure drop from relative permeabilities

Sáez and Carbonell predict liquid holdup and pressure drop in trickle flow through
packed beds from two fitted relative permeabilities, one for each phase. The
derivation holds when it is redone, and the printed mean deviations agree with one another, but
the calculated effect of a surfactant on the dynamic liquid holdup (Table 5, no gas
flow) does not follow from the model. The printed Eq. 35, which probably gave those values,
lacks a factor, the Eötvös number of water. **With that factor restored, the largest factor by which
the two surfactant solutions can raise the model's dynamic holdup in any bed of
porosity 0.26 <!-- claim: t5_eps_dense --> or more is 1.051 <!-- claim: t5_corrected_max_sol2_dense -->, less than all eight measured factors, 1.07 <!-- claim: t5_exp_min --> to
1.48 <!-- claim: t5_exp_max -->.** The paper prints 1.81 <!-- claim: t5_calc1 --> and 2.12 <!-- claim: t5_calc2 --> and concludes that its correlation tends to
overestimate the effect.

**Source.** Sáez, A. E. and Carbonell, R. G. (1985), *Hydrodynamic parameters for
gas-liquid cocurrent flow in packed beds*, AIChE Journal **31**(1) 52-62,
[doi:10.1002/aic.690310105](https://doi.org/10.1002/aic.690310105). Read on the
native 300 ppi page images; journal page = PDF page + 51 (PDF page 1 opens on the end
of the previous article).

- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (groups, the stagnant-gas closed form, the coupled pair with its analytic
  Jacobian solved by `pymrm.newton`, the scalar elimination solved by `brentq`, the
  Table 5 ratios and the printed-arithmetic helpers), tested by `test_model.py`.
- `data/`: the printed numbers (strings), Figure 8 digitised by `data/digitise.py`
  (it takes the PDF path; no image is stored), and independent check values, each
  with a provenance sidecar.

## The model

The pair of two-fluid momentum balances with saturation-only relative permeabilities,
$k_L = \delta^{a}$ and $k_G = S_G^{c}$ with the two printed exponents, which gives holdup (Eq. 51)
and pressure drop (Eq. 50) together. The page checks where the paper's printed results are decided
by its printed relations.

## What the page establishes

| | |
|---|---|
| derivation chain | re-derived; Eq. 51 is Eq. 21 without the gas weight, which moves the holdup by -2.0155e-4 <!-- claim: T_eps_L_shift_eq51_vs_eq21 --> relative at the test condition; Eq. 34's rounded exponent sits 0.305 <!-- claim: exp34_halfunits_from_0p41 --> half-units of its last digit from 1/a and moves the stagnant-gas δ by a relative 0.0036895 <!-- claim: T_delta_shift_041_vs_inv_a --> |
| coupled model at the test condition of the notebook (air-water, spheres) | holdup 0.15705 <!-- claim: T_eps_L -->, ψ_G 292.88 <!-- claim: T_psi_G -->, -dP/dz 3436.1 <!-- claim: T_minus_dPdz_Pa_per_m --> Pa/m, coupling term 0.35217 <!-- claim: T_coupling --> |
| sensitivity of the pressure drop to the holdup | d ln ψ / d ln ε_L = 3.3813 <!-- claim: T_dlnpsi_dlneps -->; a holdup high or low by the paper's mean holdup deviation moves ψ_G by a relative 0.5681 <!-- claim: T_psi_factor_plus_12p7 --> or -0.33721 <!-- claim: T_psi_factor_minus_12p7 --> |
| Table 5, largest ratio the corrected model can give (densest packing of equal spheres) | 1.0361 <!-- claim: t5_corrected_max_sol1_dense --> and 1.0510 <!-- claim: t5_corrected_max_sol2_dense -->, against the printed Calc. values |
| measured ratios above that bound | 8 <!-- claim: t5_n_exp_above_bound --> of 8; smallest margin 1.0328 <!-- claim: t5_exp_min_over_bound_sol1 --> times the bound |
| where the printed Eq. 35 returns both Calc. values | one root, porosity 0.71 <!-- claim: t5_printed_eps --> (0.63 <!-- claim: t5_printed_eps_lo --> to 0.78 <!-- claim: t5_printed_eps_hi -->, across the rounding of the printed Calc. values), Eo*_o 19.006 <!-- claim: t5_printed_Eo_o -->; correct ratios there 1.0121 <!-- claim: t5_corrected_at_printed_sol1 --> and 1.0168 <!-- claim: t5_corrected_at_printed_sol2 --> |
| printed statistics recombined | 4 <!-- claim: stats_n_within_allowance --> of 4 inside their rounding allowance; Table 7 holdup at 0.763 <!-- claim: t7_eps_gap_over_allowance --> of it |
| Figure 8, readable markers | 13 <!-- claim: fig8_n_readable --> readable markers (the paper states 59 points; the others are in blobs); 7 <!-- claim: fig8_n_above_plus --> above the upper dashed line, 1 <!-- claim: fig8_n_below_minus --> below the lower one; the readable markers stand apart and are not a sample of the 59 |
| newton against brentq over the sweep | below 1e-10 <!-- claim: sweep_newton_vs_brentq --> |

## The finding

The paper writes "From these results we can see that the ratio of dynamic holdups
tends to be overestimated by our correlation. This could be due in part to the lack
of accuracy of Eq. 8" (p. 58). The printed Eq. 35 drops a factor Eo*_o, re-derived
here from Eqs. 8, 24 and 34; with it restored, the model's ratio is bounded for every
porosity down to the densest packing of equal spheres (0.2595 <!-- claim: t5_eps_dense -->),
and lies below all eight measured ratios, the closest by 6.8 <!-- claim: t5_margin_halfunits_sol1 --> and
9.8 <!-- claim: t5_margin_halfunits_sol2 --> half-units of the last printed digit,
so the corrected model under-predicts them. In a denser bed of mixed sizes the bound would
reach the smallest measured ratio of a solution only below porosity 0.1487 <!-- claim: t5_eps_bound_meets_exp -->. The paper's main
observation from Table 5 does not depend on Eq. 35: the measured ratios fall with the liquid
flux, while the model's ratio is the same at every flux, which the authors take as a sign that
the relative permeability depends on the Weber number (p. 58).

The paper writes "Note that the majority
of the pressure drop data lies in the ±30% region (Figure 7), whereas the liquid
holdup data lie between the −20% and the +20% lines (Figure 8)." (p. 59). Of the 13 <!-- claim: fig8_n_readable -->
readable markers, 8 <!-- claim: fig8_n_outside --> lie outside the drawn band by more than the reading
error; 1 <!-- claim: fig8_n_near --> more sits within one reading error of it. The readable
markers are the ones that stand apart, so they are not a sample of the 59 points the paper states.
The rest sit in blobs of touching markers. At least one of these, an open triangle, sits on the lower line within its
reading error; apart from a corner of it, 0 <!-- claim: fig8_n_blobs_beyond --> blobs extend beyond a line by more than the reading error.
So 8 <!-- claim: fig8_n_outside --> of the 59 points, if not more, lie outside the drawn band and most lie inside it: the
paper's sentence is too strong for its figure, not reversed.

Table 7 splits the points at a column-to-particle ratio of 20. Those below it were by the paper's
account (p. 58) not used in the fit of the gas exponent, and their mean deviations are no larger than
those of the fitted points, for holdup and for pressure drop (the paper notes this too, p. 59, and
draws no conclusion from it). The split cannot be checked: the plot of the fitted points (Figure 5)
contains symbols that Table 6 places below 20.
Fitted constants are
not refitted, and nothing on the page says whether saturation-only relative
permeability is right for trickle beds.

## Not done

Figure 4 (Eq. 34 against the stagnant-gas points, among them the data of Jesser and Elgin that
were not used in the fit), Figure 7 (pressure drop, 49 points) and Figure 5 (the refit of the gas
exponent) are not digitised on this page, so it does not check these comparisons.

## Corrections

- 2026-12-23: said that the surfactant test of Table 5 is the only comparison outside the fitted
  laws whose inputs are printed. The paper does not print the porosity and diameter of that bed or
  the surface tension of water, and it does test Eq. 34 on independent data, those of Jesser and
  Elgin (p. 57), with the inputs plotted in Figure 4.
- 2026-12-23: the reuse advice said that another relative-permeability law only needs new power
  laws in `pair_residual`. Another functional form also needs new Jacobian entries, or newton
  can fail to converge, and a new `eliminated`, or the second route returns the holdup of the old law.
- 2026-12-23: counted the Ergun constants `150` and `1.75` as a third approximation of the paper's
  derivation. The paper sets `180` and `1.8` in Eqs. 19 to 34 and recommends them for
  two-phase flow when a bed has no single-phase data (p. 60); the shift is a sensitivity. The third
  approximation is the neglected capillary-pressure gradient, which the page does not test.
- 2026-12-23: gave the bound on the surfactant ratio for any packed bed. It is computed for the
  densest packing of equal spheres and more open beds; beds of mixed sizes can be denser.
- 2026-12-23: said that the deviations of Table 7 are not out-of-sample. That holds for the totals;
  the points below a column-to-particle ratio of `20` were by the paper's account not fitted.
- 2026-12-23: the reuse advice said that `M.solve_pair` returns holdup and pressure drop. It returns
  δ and ψ_G; `M.state` turns them into both.
- 2026-12-23: called the coupling term the share of the liquid balance taken by the gas drag. It is
  the gas drag relative to the weight of the liquid.
