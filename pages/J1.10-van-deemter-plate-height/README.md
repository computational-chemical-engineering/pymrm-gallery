# J1.10: The van Deemter equation: the derivation holds, the constants are uncertain

**Catalog ID:** `J1.10` · **Section:** J · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S4` (1-D transient PDE) · **Data tier:** 6 (the source's own
four printed tables, transcribed; **no figure digitised**, two values read by eye from Fig. 12)

A chromatographic column carries a mixture past a material that holds each
component back for a different time; on the way each band widens, and the plate
height $H$ measures how fast. In 1956 van Deemter, Zuiderweg and Klinkenberg
wrote $H = A + B/u + Cu$, with $u$ the velocity of the carrier, as the sum of
three causes: irregular flow through the packing ($A$), molecular diffusion along
the column ($B/u$) and slow exchange with the material ($Cu$). This page repeats
their steps from the Gaussian band to the formula, and also solves the material
balance of the column numerically without using the formula. **If the
exchange rate is proportional to the distance from equilibrium, as the paper
assumes, the derivation holds, but the constants are uncertain: for the
gas-liquid columns they rest on 36 <!-- claim: table4_n_plate_heights --> plate heights, and the paper's two fits to one column
give a different $A$ (0.3 and 0.8 mm) where the theory requires the same.**

Reproduces J. J. van Deemter, F. J. Zuiderweg and A. Klinkenberg, "Longitudinal
diffusion and resistance to mass transfer as causes of nonideality in
chromatography", *Chemical Engineering Science* **5**(6) 271-289 (1956),
doi:10.1016/0009-2509(56)80003-1, the paper behind $H = A + B/u + Cu$.

Built from the native-resolution scan (confirmed with `pdfimages -list`). **The
text layer was used for nothing numeric**: it misreads the journal *volume* in the
document's very first line, extracting `Vol 6` where the page prints `Vol. 5`.
Every table cell, equation constant and quoted glyph was read on a digit-scale
crop of a render at the scan's resolution.

**The paper prints four tables, not two.** Table 1 (p. 277) is the feed-volume
experiment, Table 2 (p. 280) is Simpson & Wheaton's ion-exclusion data restated,
Table 3 (p. 281) is the plate heights derived from Table 2, and Table 4 (p. 286)
is the gas-liquid plate heights of eqs. (54) and (55), which the paper says were
obtained by Keulemans (p. 273). All four are
transcribed; the two that carry the plate height are 3 and 4.

**Apart from two values read by eye from Fig. 12, no point was taken off any figure.** The two
values (the n-butane points at 3.4 and 3.5 mm/s) are used in one comparison, in section 4 of the
notebook. The ambiguous readings were settled by
arithmetic constraints the tables impose on themselves (the doubling series of
Table 2's velocities, the constant column length $nH$ and the particle diameter
$H/(H/d_p)$ of Table 3); the readings in Table 4 that Figs. 11 and 13 were
consulted for also follow from inside Table 4 alone, from its ascending velocity
column and from eq. (55), and the page shows it. Two printed *curve labels* on
Fig. 8 are read as text, and used only to identify which of Table 3's two printed
endpoints came from which route.

## Fit, not test, where it matters

**The constants of eqs. (54) and (55) were fitted by the authors to the Table 4
points this page compares them against**, twelve per formula. The paper calls
those of (54) uncertain: "the values of the
constants in (54) are highly uncertain, owing to the relatively small number of
experimental data that were available". Every residual against Table 4 here is
a *goodness of fit*, is called one, and is reported beside a null baseline (the
best constant $H$, which every fit beats).

The same applies to $\lambda$ and $D_{II}$: the authors extracted them *from*
Table 3, so refitting Table 3 reproduces their extraction, not an independent
measurement of either constant.

## What the page shows

- **The 1956 algebra is sound.** (34) to (38), (38) + (45, 46, 48) to (49) and its
  $C$, (38) + (41, 50, 51) to (52): each residual simplifies to exactly zero. A
  separate route, the Laplace transform of eqs. (29)/(30), whose residence-time
  cumulants give $H = \kappa_2/\kappa_1^2$, reproduces eq. (38) symbolically as well.
  The paper credits the approximations behind its Gaussian to van der Waerden, notes
  that Klinkenberg and Sjenitzer had computed the same variances (pp. 280, 287), and
  calls itself an extension of Glueckauf's work (p. 273).

- **Eq. (38), computed without eq. (38).** Integrating eqs. (29)/(30) in time
  with pymrm and reading $H$ from the difference of the first two time moments
  at two interior stations agrees to 4.1e-5 <!-- claim: pymrm_H_vs_eq38_rel -->.
  The two-station difference cancels the inlet condition and the pulse shape (the
  outlet must be far downstream of the second station): swapping a Danckwerts
  inlet for a Dirichlet one moves $H$ by below 1e-5 <!-- claim: pymrm_bc_insensitivity -->
  relative (a bound, because it is a difference of two nearly equal plate
  heights), while the same swap read from one station is not cancelled. In closed
  form, for this column (50-100 mesh, 0.091 mm/s) and with the mean and variance of the
  inlet pulse subtracted, a Danckwerts inlet makes a plate height read from one station
  -7.5e-4 <!-- claim: single_station_entrance_err_600mm --> from eq. (38) at 600 mm
  and -2.2 % <!-- claim: single_station_entrance_err_20mm --> at 20 mm; a Dirichlet
  inlet makes none.

- **A refinement study with a known answer.** First-order upwind adds $uh/2$ of
  numerical dispersion, so switching the limiter off must shift $H$ by *exactly
  $h$*. Measured coefficient: 0.99999 <!-- claim: pymrm_upwind_dispersion_coeff -->.
  With the van Leer correction the observed order of $H$, from successive
  differences on four nested grids, is at least 2.5 <!-- claim: pymrm_grid_order -->
  and at most 3.5 <!-- claim: pymrm_grid_order -->; bare upwind is first order.

- **The time march, measured.** The step is linear apart from the van Leer
  limiter, which the march takes as a correction deferred to the start of the
  step: one factorised matrix for the whole run. The same theta scheme with the
  limited flux implicit, solved by `newton` with the exact Jacobian of
  `ConvFluxTVD`, gives the same two-station $H$ to
  below 1e-5 <!-- claim: pymrm_deferred_vs_newton_H_rel -->. Over a 16-fold change of the
  step, $H$ moves below 1e-6 <!-- claim: pymrm_dt_swing_H -->; with the limiter
  off, Crank-Nicolson's order on the concentration at a fixed time departs from 2
  by below 0.1 <!-- claim: pymrm_dt_order_upwind_dev -->, and backward Euler is
  first order.

- **$D_{II}$ and $\lambda$ recovered from Table 3.** Refitting eq. (49) on the
  five varying-flow rows gives $\lambda$ = 2.99 <!-- claim: lambda_from_table3 -->
  against the printed 3 (0.24 % <!-- claim: lambda_from_table3_rel_dev -->) and
  $D_{II}$ = 1.35e-10 <!-- claim: DII_from_table3_m2s --> m² s⁻¹ against the
  printed "$1.3\times10^{-10}$" (3.7 % <!-- claim: DII_from_table3_rel_dev -->). One
  standard error of the five-row fit is 0.4 <!-- claim: lambda_from_table3_se --> in
  $\lambda$ and 7 % <!-- claim: DII_from_table3_se_rel --> in $D_{II}$, and the two
  errors are linked (correlation -0.75 <!-- claim: table3_fit_error_correlation -->).
  The extraction is **almost independent of $D_I$**, for which the paper gives only
  "about 10 times" $D_{II}$: it moves only 1.8 % <!-- claim: DII_D_I_sensitivity --> as
  $D_I$ is swept twofold and then removed altogether. One pair of constants does not
  describe all particle sizes: the paper lets $\lambda$ vary with the size (p. 282).

- **The film thickness, three inversions for two columns.** 10.06 <!-- claim: df_celite_n_butane_um -->,
  10.57 <!-- claim: df_celite_iso_butane_um --> (both Celite) and
  8.66 <!-- claim: df_sterchamol_um --> µm (Sterchamol),
  against the paper's $\approx 10$, $\approx 10$ and 9 µm. Eq. (56)'s coefficient
  comes back at 3.333e-8 <!-- claim: eq56_coefficient --> against the printed
  "$3.3\times10^{-8}$".

- **Table 1's `calc` column, every value, and what it gives.** The column
  depends on one number, $v\sqrt n = \Delta S_0/4$. If the authors evaluated eq. (20)
  and rounded, the printed values give $\Delta S_0$ = 166.0 <!-- claim: table1_dS0_window_lo_ml -->
  to 167.4 <!-- claim: table1_dS0_window_hi_ml --> ml (edges in closed form from
  eq. (20)), above the paper's own "$\sim$ 165 ml", which is written with a tilde
  and is therefore not a defect. If they read Fig. 3 to a hundredth (the paper says that the
  calculation of the plate number is "most easily performed with the aid of Figs. 3 and 4", p. 276), the
  window is 164.1 <!-- claim: table1_dS0_window_wide_lo_ml --> to
  169.5 <!-- claim: table1_dS0_window_wide_hi_ml --> ml and contains the paper's
  "$\sim$ 165 ml".

- **Table 3 rebuilt from Table 2 by the paper's two routes.** Median deviation
  2.1 % <!-- claim: table3_n_median_rel_dev --> over the printed endpoints; split
  **by route**, the height route (median 1.6 % <!-- claim: table3_n_median_height_route -->)
  is closer than the width route (2.2 % <!-- claim: table3_n_median_width_route -->).
  The rounding of Table 2 alone allows the height route a smaller range of $n$ than
  the width route in 7 <!-- claim: table3_rounding_favours_height_rows --> of the nine
  rows, and it does not explain the largest deviation of the height route, which is
  4.3 <!-- claim: table3_height_dev_over_rounding_max --> times the ± range that this rounding allows it.
  The printed pair is in ascending order, so route and endpoint are not the same
  split: Fig. 8's own printed labels fix low = height for the 50-100 mesh row, and
  the page prints the rows where the two routes invert.

- **One misprinted denominator, in eq. (21).** The paper's own Fig. 4 follows the
  correct form, so its results are not affected. Eq. (21) as printed carries
  $(a+\delta)/\delta$ where the derivation and the paper's *own* eqs. (24) and
  (25) require $(a+\delta)/a$: as printed it tends to 2
  <!-- claim: eq21_printed_a0_limit --> in the limit eq. (24) fixes at 4, and
  diverges where eq. (25) fixes it at $a+\sqrt{2\pi}$. Eq. (22) is not free, it is
  exactly the inflection condition of eq. (19), verified symbolically, so the
  denominator is the only thing left, and deriving $\Delta s$ from eq. (19)'s own
  inflection point returns the printed term with $a$ underneath at residual
  exactly zero. As printed, the width route to the plate number has a root for
  only 2 <!-- claim: eq21_printed_solvable_rows --> of Table 2's nine conditions.
  **Reported, not repaired**: quoted verbatim, shown to fail its own two limits,
  and the corrected form used with every dependent number labelled.

- **The velocity convention, stated rather than assumed.** The List of Symbols
  (p. 288) defines $u$ as *interstitial*; Tables 2 to 4 and Figs. 11 to 14 are
  headed *superficial*. Fig. 9 converts (abscissa $uF_Id_p$); the gas-liquid
  section does not appear to: the quoted $2\gamma D_I = 8\times10^{-6}$ m² s⁻¹ is
  numerically identical to eq. (54)'s iso-butane $B$ read in mm² s⁻¹, i.e. with
  $F_I = 1$, and implies $\gamma$ = 0.444 <!-- claim: gamma_iso_butane_superficial -->,
  below the paper's own stated range. $F_I$ is not printed for those columns, so
  **the ambiguity cannot be closed**; the page prints the band of $F_I$ each
  reading needs and notes that $2\lambda d_p$ is immune because the eddy term
  contains no $u$.

## What pymrm adds

Not the plate height: eq. (38) is exact for this model and the page proves it
twice. What it adds is a number for the paper's own *unquantified* condition.
Eqs. (33)/(34) hold "for locations $z$ much larger than both $2D/u$ and
$F_Iu/\alpha$", and how much larger is not said there. The nearest number is in the
plate theory, which uses the Gaussian for "say $S'/v > 100$" (p. 274), about 100
plates. At 100 plates the skewness of this model is
0.24 <!-- claim: skewness_100_plates_min --> to
0.34 <!-- claim: skewness_100_plates_max --> for the nine conditions of Table 3.

Because the cumulants of a linear column are exactly additive in $z$, $\kappa_3$
and $\kappa_4$ per unit length give the skewness and excess kurtosis of a column
of any length in closed form. **Both of the paper's groups fall as $1/z$; the
skewness falls only as $z^{-1/2}$.** For the 50-100 mesh packing at 0.091 mm/s, one
of the nine conditions of Table 3, the groups are
2.4e-3 <!-- claim: group1_at_recovered_column --> and
3.4e-3 <!-- claim: group2_at_recovered_column -->, comfortably "$\ll 1$", and the
elution curve is still skewed by 0.14 <!-- claim: skewness_at_recovered_column -->;
over the nine conditions, with the paper's $\lambda$ (that of the nearest mesh size where it gives none), it runs from 0.11 <!-- claim: skewness_table3_min -->
to 0.56 <!-- claim: skewness_table3_max -->.
Reaching a skewness of 0.05 needs a column 8.2 <!-- claim: z_for_skewness_over_column -->
times longer (in closed form, and checked by a root find).

All four cumulants come from the Laplace expansion, so every quoted shape number
is analytic; the pymrm run is the *check* on them, and it is reported with its
caveat. The PDE reproduces $\kappa_3$ to 0.21 % <!-- claim: pymrm_kappa3_vs_laplace_rel -->
and $\kappa_4$ to 1.5 % <!-- claim: pymrm_kappa4_vs_laplace_rel --> at the
reference settings, but neither is a converged discretisation error: the grid
error on the higher cumulants is positive and the time error negative, and the
page prints the $\Delta t$ table in which both deviations change sign. $H$ itself
has no such problem: it is grid-limited and barely moves with $\Delta t$.

## What the page cannot conclude

- **Nothing about whether eq. (53) is right.** Its constants were fitted to the
  points it is compared with. Two of the paper's checks compare the two gases on Celite
  and do not need the film thickness: the slope ratio, which its fit passes (1.6 against
  1.448 <!-- claim: slope_ratio_theory -->), and an equal eddy term for both gases,
  which its fit fails (0.3 against 0.8 mm). Free fits decide neither: they give a
  slope ratio of 1.4 <!-- claim: celite_slope_ratio_free --> ± 0.4
  <!-- claim: celite_slope_ratio_free_se --> and eddy terms
  0.6 <!-- claim: celite_A_gap_mm --> ± 0.5 <!-- claim: celite_A_gap_se_mm --> mm apart
  (one standard error, unweighted). The source is not consistent on two of the
  n-butane points: at `3.4` and `3.5` mm/s Table 4 and Fig. 11 have `2.7` mm, and
  Fig. 12 has about `3.4` and `3.5` mm. These are the same numbers as the two velocities, so a
  plotting slip is possible; the cause is not established. The page uses Table 4. With the two values of
  Fig. 12 the free eddy terms are 0.0 <!-- claim: celite_A_gap_fig12_mm --> ± 0.5
  <!-- claim: celite_A_gap_fig12_se_mm --> mm apart and the slope ratio is
  2.1 <!-- claim: celite_slope_ratio_fig12 --> ± 0.8 <!-- claim: celite_slope_ratio_fig12_se -->,
  so the gap between the free eddy terms depends on which of the two sets is right. The n-butane fit
  has the same rmse with either set of values, 0.21 <!-- claim: celite_n_butane_rmse_fig12_mm -->
  and 0.21 <!-- claim: celite_n_butane_rmse_table4_mm --> mm, so the fits do not tell which values are right.
- **Nothing about the transfer coefficients, eqs. (44) and (50).** They are used as
  printed, with the factors $\pi^2$ for a sphere and $\pi^2/4$ for a film. For the
  plate height, diffusion in a sphere or a film gives `15` and `3` instead (`J1.5`).
  With those, the same slopes give a $D_{II}$ that is $\pi^2/15$ = `0.66` times and a
  $d_f$ that is $\sqrt{12/\pi^2}$ = `1.10` times the paper's value.
- **Nothing about whether the eddy term differs between the two columns.** The free
  $A$ of Sterchamol lies 2.4 <!-- claim: sterchamol_A_below_celite_t --> standard
  errors below the 0.3 mm of eq. (54), but the free $A$ of the Celite rows is too
  uncertain for the paper's "certainly smaller".
- **Nothing about $\gamma$ or $d_f$ as physical quantities.** They are the
  paper's own inversions, redone, and the velocity convention moves them in
  opposite directions: $\gamma$ up by $1/F_I$, $d_f^2$ down by $F_I$, each by up
  to the factor the paper's own range of $\gamma$ allows (printed on the page).
  $\lambda$ is untouched by it: the eddy term carries no $u$.
- **Nothing about Simpson & Wheaton's measurements.** Their paper is not on disk
  and was not consulted; Table 2 is van Deemter et al.'s restatement.
- **Nothing about the ion-exclusion column's geometry.** Its length is printed
  nowhere; the 558 <!-- claim: table3_recovered_length_mm --> mm used here is
  recovered from Table 3 and is an inference.

## Files

```
index.py       the page source (jupytext percent format), paired with index.ipynb
index.ipynb    the executed page
model.py       Column (eqs. 29/30), the moment readings, eqs. (20) to (22) and the fits
test_model.py  fast checks of model.py
meta.yaml      metadata, printed defects, inferences, fit-vs-test labelling
data/          four tables + the printed scalars, each with a provenance sidecar
```

**Cite the source, not this page.**

## Corrections

- 2026-11-19: said that $H$ "moves 1.2 × 10⁻⁶ over 8× in $\Delta t$". The van Leer
  correction of that march read the inlet data of $c_{\text{in}} = 1$ at every
  step instead of the current inlet value (reproduced with the old code); with
  the current inlet value $H$ moves below 1e-6 <!-- claim: pymrm_dt_swing_H -->
  relative over a 16-fold range of the step.
- 2026-11-19: said that the time order of $\mu_1(z_2)$ was claimed "between 1.5 and 2.5" and that the orders "fall from about 2 at the coarse end to about 1". Both came from the same stale inlet data. With the current inlet value the successive differences of $\mu_1(z_2)$ change sign 1 <!-- claim: pymrm_dt_mu1_sign_changes --> time on the ladder, so the limited march has no regular order there, and the page claims a time order only with the limiter off.
- 2026-12-23: said that Table 4 (and Table 1) was measured by the authors. The paper says that the gas-liquid results were obtained by Keulemans (p. 273), and does not say who measured Table 1.
- 2026-12-23: gave the additive Gaussian as the paper's own contribution. The paper credits its approximations to van der Waerden, says that Klinkenberg and Sjenitzer had the same variances, and calls itself an extension of Glueckauf's work.
- 2026-12-23: said that only the gas-liquid section gives a three-term formula and that it reuses $\lambda$ and $D_{II}$ of the ion-exclusion section. Eq. (49) has three terms too, and the gas-liquid section finds its own values.
- 2026-12-23: said that the formula rests on twelve points and three numbers. Table 4 has 36 plate heights, twelve for each of three formulas.
- 2026-12-23: said that the free Sterchamol $A$ is also consistent with the 0.3 mm of the Celite column (it lies 2.4 <!-- claim: sterchamol_A_below_celite_t --> standard errors below), and that the slope ratio is the paper's only test of eq. (53). There is a second one, an equal eddy term for both gases, which eq. (54) fails.
- 2026-12-23: said that eq. (53) can be evaluated from printed quantities, each constant being a product of them. The paper finds $\gamma D_I$, $\lambda$ and $d_f$ from the fitted constants.
- 2026-12-23: said that the difference of two stations cancels every exit effect. It cancels only what happens before the first station; the second station must be well upstream of the outlet.
- 2026-12-23: the reuse advice offered `Column` for Rosen's breakthrough (`J1.7`), which is diffusion in spheres, and for a simulated-moving-bed section, which does not start empty; and it put capillary columns three orders of magnitude from "these columns" with ranges that mixed in the ion-exclusion column.
- 2026-12-23: said that the paper states that its constants were read off graphs (it does not say how they were found), that it gives nothing on $D_I$ of the ion-exclusion system (it says about 10 times $D_{II}$), that the appendix restates the same two conditions (it has three), and that Table 3's second determination cannot be reproduced because of eq. (21) (only the printed equation is wrong, Fig. 4 is right); and printed $D_{II}$ as `1.34e-10` for `1.35e-10`.
- 2026-12-25: said that a one-station plate height is only slightly out "because a Danckwerts inlet happens to put very little of an entrance effect into the first two moments here". A Danckwerts inlet adds an entrance effect to the one-station reading, -7.5e-4 <!-- claim: single_station_entrance_err_600mm --> from eq. (38) at 600 mm and -2.2 % <!-- claim: single_station_entrance_err_20mm --> at 20 mm in closed form; a Dirichlet inlet adds none. The one-station run in the break table has a small error because its grid error has the opposite sign and is somewhat larger than the entrance effect.
- 2026-12-25: said "These constants hold for the 50-100 mesh rows only". Only the value of $\lambda$ does; the paper lets $\lambda$ vary with the particle size and keeps one $D_{II}$ (the dashed lines of Fig. 9 run parallel to the solid line).
- 2026-12-25: said that the pymrm run "is the only thing on the page that can test eq. (38) without using eq. (38)". The Laplace cumulants give $H$ without using eq. (38) as well.
- 2026-12-25: said "The 50-100 / 0.091 row is the worst of the nine". It is the worst for the height route only; the width route deviates more on other rows.
- 2026-12-25: said that the height route must beat the width route because Table 2's widths are integers (the rounding favours it in 7 <!-- claim: table3_rounding_favours_height_rows --> of the nine rows only), that the intercept and the slope of the fit of eq. (49) are independent (their errors have a correlation of -0.75 <!-- claim: table3_fit_error_correlation -->), and that the smallest break is 1 times the error of its baseline (it is 0.1 times).
