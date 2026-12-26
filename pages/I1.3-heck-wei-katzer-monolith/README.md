# I1.3: Heck, Wei & Katzer 1976: what the 1-D monolith model is adequate for

**To predict where a catalytic monolith channel lights off at the paper's 316 <!-- claim: paper_TG_inlet_fig1 --> °C inlet with 4 % <!-- claim: CO_inlet_fraction --> CO, a steady one-dimensional model comes
close to a two-dimensional round-tube model if it uses the Nusselt number of a round
tube; with the constant value of a square channel it is about twice as far off.** The
difference equals a change of inlet temperature of 2.4 <!-- claim: fig_shift_GT_at316 --> to
2.9 <!-- claim: equiv_shift_GT_at316 --> °C with the round-tube entrance correlation of the paper's Fig. 12, slightly more than the
"less than a 2 °C difference" it states, against 2.6 <!-- claim: fig_shift_round_at316 --> to
3.1 <!-- claim: equiv_shift_round_at316 --> °C with the constant round-tube value and 5.0 <!-- claim: fig_shift_const_at316 --> to
5.7 <!-- claim: equiv_shift_const_Nu_at316 --> °C with the constant square-channel value of its Fig. 2; each range spans two sets of gas properties, one
estimated and one read from the paper's Figs. 2 and 3. At a 340 <!-- claim: inlet_T_high_C --> °C inlet these shifts are
6.3 <!-- claim: fig_shift_GT_at340 --> to 6.8 <!-- claim: equiv_shift_GT_at340 -->, 9.0 <!-- claim: fig_shift_round_at340 --> to
11.2 <!-- claim: equiv_shift_round_at340 --> and 13.1 <!-- claim: fig_shift_const_at340 --> to 15.5 <!-- claim: equiv_shift_const_at340 --> °C. Both models leave out conduction along the wall
and thermal radiation; the paper expects these to move the light-off point towards the entrance (p. 483).

- **Structure:** `S6` (2-D PDE)
- **Reference:** Heck, R. H., Wei, J. & Katzer, J. R., *Mathematical Modeling of
  Monolithic Catalysts*, AIChE Journal **22**(3) 477-484 (1976),
  doi:10.1002/aic.690220310
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`duct` and `square_spectral` for Table 1, `Graetz` for the developing
  tube problem with a deferred-correction and a `ConvFluxTVD`/`newton` solver,
  `Voltz` and `Channel` for the reacting 1-D and 2-D channel with light-off
  root-found inside its axial step), tested by `test_model.py`.
- **Data:** tier 6, the paper's own printed values (Table 1 and the constants and
  results it states), and tier 7, points read off its drawn curves, all from the
  300 ppi page bitmaps, each file with its `.meta.yaml` sidecar.
- **Runtime:** about 10 minutes, half of it the defect-injection table, which
  re-runs the reacting model four times with one defect each.

## What is read from the figures

Characters printed inside a figure's frame (annotation boxes, tick labels, curve and
case labels) are in the printed-values file; the notebook lists and counts them. Points
read off drawn curves are in `data/heck-1976-figure-reads.csv` with their reading error:

- Fig. 2's lit plateaus give an adiabatic rise of
  424 <!-- claim: fig_dTad_K --> K, which confirms the 425 <!-- claim: dTad_reconstructed --> K
  reconstructed from gas properties. The light-off jumps of Figs. 2 and 3 need a
  mass-transfer group $\beta$ that is 1.10 <!-- claim: fig_beta_factor_min --> to
  1.19 <!-- claim: fig_beta_factor_max --> times the reconstructed one.
- Fig. 1 contradicts them. Its mass-transfer line has a slope of
  0.24 <!-- claim: fig1_beta --> kmol/(m2 s), 63 <!-- claim: fig1_beta_over_fig_beta --> times
  the $\beta$ of Figs. 2 and 3, and the operating points B and C stated on p. 478 belong
  to that line. The page follows Figs. 2 and 3.
- Fig. 12 draws the paper's 2 degC comparison itself: a 2-D run at 316 <!-- claim: paper_TG_inlet_fig1 --> degC
  between 1-D runs at that temperature and at 314 <!-- claim: sampled_T_fig12_third --> degC.

Profile shapes and the conversion curves of Figs. 4 to 6 are not compared.

## Table 1, derived rather than quoted

| cell | printed | this page | route |
|---|---|---|---|
| circle, $Nu_H$ | 4.364 | 48/11 | closed form |
| triangle, $Nu_H$ | 3.111 | 28/9 | closed form |
| square, $Nu_H$ | 3.608 | 3.607950 <!-- claim: nu_h1_square_pymrm --> | pymrm FV and Fourier-Galerkin |
| circle, $Nu_T$ | 3.657 | 3.656793 <!-- claim: nu_t_circle_pymrm --> | pymrm FV, equal to `A3.15`'s Graetz limit |
| square, $Nu_T$ | 2.976 | 2.977523 <!-- claim: nu_t_square_pymrm --> | pymrm FV and Fourier-Galerkin |

Four agree with every printed digit. The fifth does not: `2.976` implies
[2.9755, 2.9765], which excludes the computed value, and the page does not
attribute it, because Table 1's source (Shah and London 1971) was not consulted.

## Claim 1: the singularity is real, and lies downstream of the flux zero

At the zero of the imposed wall flux the Nusselt number of eq. (19) has a
vanishing numerator, so it passes through zero. The pole is the zero of
$T_w - \bar T_G$, 8.7 % <!-- claim: nu_pole_downstream_fig9 --> further
downstream in both printed flux functions. The paper knows this: the next sentences of
the same paragraph give the mechanism, and Fig. 8 draws the zero and the pole apart. Its
sign statements put the pole between 0.032 <!-- claim: paper_X_sign_negative_Nu --> and
0.033 <!-- claim: paper_X_sign_positive_Nu -->, and the solve puts it
4.1 <!-- claim: nu_pole_below_bracket_centre_pct --> % below the centre of that
bracket. The lower position is probably a misprint, because the wall temperature cannot
rise as fast as Fig. 9 draws between the two labels: the curve labelled with it is the
profile of this solve at 0.030 <!-- claim: fig9_X_of_curve_labelled_0p032 -->, where the
paper's sign statement is correct.

## Three meanings of $X^{*}$

The Notation's $4x/(D\,Re\,Pr)$ (eq. 9), eq. (15)'s $x/(D\,Re\,Pr)$ (every figure
abscissa) and the Grigull-Tratz correlations' $1000\,x/(D\,Re\,Pr)$, each settled
against a computation. The printed $\bar T^{*}(0.25) = 0.0224$ settles the second
and is itself 5.9 % <!-- claim: Tbar_X025_paper_grid_error --> above the converged
value. On this page a uniform ten-point radial grid is 2.0 % <!-- claim: Tbar_X025_nr10_uniform_error --> too high and a
wall-clustered one 6.2 % <!-- claim: Tbar_X025_nr10_clustered_error -->. The paper's description of its grid gives ten points and
an axial spacing, not their radial spacing, so the cause is not established.

## Claim 2: the paper's thresholds are sampled; these are root-found

The paper's two light-off windows are quoted from sampled cases at two different
channel lengths (Fig. 2 to 0.20, Fig. 11 to 0.50). Root-found at each figure's
length the models reproduce both statements. The gap between the page's two thresholds,
-10.83 <!-- claim: T_windows_length_artefact_C --> degC, is
-13.42 <!-- claim: T_windows_length_term_C --> degC of length and
+2.59 <!-- claim: T_windows_model_term_C --> degC of model; the paper's sampled cases are too far
apart to test it. On a common length the
2-D model needs a higher inlet temperature than either 1-D model,
+4.13 <!-- claim: T_low_2d_minus_1d_const_L025 --> degC over the constant square-channel Nu 1-D
at $L^{*} = 0.25$, of which +2.07 <!-- claim: T_low_shape_effect_L025 --> degC is
channel shape (square-channel Nu against a round tube, a mismatch the paper's own
Fig. 12 comparison does not have).

The "less than a 2 degC difference in inlet gas temperature" is the paper's Fig. 12, at a
316 degC inlet; its drawn curves give 1.5 <!-- claim: fig12_drawn_shift_C --> +/-
0.5 <!-- claim: fig12_drawn_shift_error_C --> degC (the reading errors of the three positions, in quadrature).
Fig. 11 draws the same 2-D run with its light-off spike at 0.186 <!-- claim: read_fig11_spike --> instead of
the kink at 0.180 <!-- claim: read_fig12_2D_kink --> of Fig. 12, which between the kinks of Fig. 12's 1-D curves makes the shift
1.9 <!-- claim: fig11_spike_shift_C --> +/- 0.4 <!-- claim: fig11_spike_shift_error_C --> degC. The
equivalent inlet shift of the page's models, as a ratio to the claim:

| 1-D model | groups | at 316 degC | 310 degC | 340 degC |
|---|---|---|---|---|
| Grigull-Tratz (Fig. 12) | from gas properties | 1.43 <!-- claim: equiv_shift_GT_over_claim_at316 --> | 1.09 <!-- claim: equiv_shift_GT_over_claim_min --> | 3.41 <!-- claim: equiv_shift_GT_over_claim_max --> |
| Grigull-Tratz (Fig. 12) | from Figs. 2 and 3 | 1.21 <!-- claim: fig_shift_GT_over_claim_at316 --> | 0.93 <!-- claim: fig_shift_GT_over_claim_at310 --> | 3.13 <!-- claim: fig_shift_GT_over_claim_at340 --> |
| constant Nu = 3.608 <!-- claim: paper_Nu_used_1D -->, square (Fig. 2) | from gas properties | 2.86 <!-- claim: equiv_shift_const_over_claim_at316 --> | 2.26 <!-- claim: equiv_shift_const_over_claim_min --> | 7.74 <!-- claim: equiv_shift_const_over_claim_max --> |
| constant Nu = 3.608 <!-- claim: paper_Nu_used_1D -->, square (Fig. 2) | from Figs. 2 and 3 | 2.49 <!-- claim: fig_shift_const_over_claim_at316 --> | 1.98 <!-- claim: fig_shift_const_over_claim_at310 --> | 6.56 <!-- claim: fig_shift_const_over_claim_at340 --> |

The 310 and 340 degC columns are the page's extension; the paper makes its claim at 316.
Absolute thresholds on the page use the gas-property groups and are not the paper's
numbers. The page claims differences between models on the same parameters, and the two
light-off statements, which hold for both sets of groups.

## Corrections

- 2026-12-26: advised on `Channel.march_2d` that "the fold is explicit, and light-off is root-found
  inside its step". The fold depends on the axial step: for 1 % CO at a 300 degC inlet (base set) the
  function returns 0.060 <!-- claim: march_2d_dilute_G_dG5em4 --> at a step of 5e-4 and `inf` at 1e-4, so an `inf` does not show
  that the channel stays cold. The same advice said "the step becomes a two-unknown wall problem" for
  $Le \ne 1$; both wall fluxes are proportional to one rate, so one scalar root remains.
- 2026-12-26: opened with "To predict where a catalytic monolith channel lights off, a one-dimensional
  model comes close to a two-dimensional round-tube model", with the inlet temperature only in the next
  sentence and without the feed. The message holds at the paper's 316 degC inlet with 4 % <!-- claim: CO_inlet_fraction --> CO,
  for models that leave out conduction along the wall and thermal radiation. The opening also said "The
  infinite Nusselt number the paper reports under a rapidly rising wall heat flux is real", without saying
  that this tube has no reaction and that its imposed flux changes sign.
- 2026-12-26: stated for the 2-D model that "about half of it channel shape" applies to the difference
  from either 1-D model. It applies to the constant square-channel value; the round-tube correlation
  has no shape mismatch.
- 2026-12-26: stated that the printed check value "measures the paper's own ten-point radial grid".
  The printed value is 5.9 % <!-- claim: Tbar_X025_paper_grid_error --> above the converged one; a uniform ten-point radial grid on this page
  is 2.0 % <!-- claim: Tbar_X025_nr10_uniform_error --> too high and a wall-clustered one 6.2 % <!-- claim: Tbar_X025_nr10_clustered_error -->. The cause is not established.
- 2026-12-26: stated "so every conclusion is a difference between models on identical parameters".
  The two light-off statements are absolute results; they are computed for both sets of groups.
- 2026-12-26: stated for the Graetz pole read from the last cell that "the radial
  convergence order drops to about one", without naming the grid. This holds on the page's uniform radial grid.

- 2026-10-31: stated that the "less than 2 degC" claim is 2 to 5 times too small for
  the constant-Nu 1-D model; the upper end is wrong. Over 310 to 340 degC the shift
  is 2.3 <!-- claim: equiv_shift_const_over_claim_min --> to
  7.7 <!-- claim: equiv_shift_const_over_claim_max --> times the claim. The notebook's
  "roughly 2.0x" was the ratio to the Grigull-Tratz shift, not to the claim; at
  316 degC the ratio to the claim is 2.9 <!-- claim: equiv_shift_const_over_claim_at316 -->.
- 2026-10-31: stated that the Grigull-Tratz 1-D shift is at or above 2 degC under
  every reconstruction variation, with the smallest +1.84 degC; that value is below
  the claim, and the shift exceeds it in 4 of 5 variations (smallest
  +1.85 <!-- claim: recon_min_equiv_shift_GT --> degC).
- 2026-10-31: `meta.yaml` stated that plausible variations of the reconstructed
  groups move the 1-D/2-D difference by under a degree; the constant-Nu equivalent
  shift spans 4.55 <!-- claim: recon_spread_equiv_shift_C --> degC
  (3.96 <!-- claim: recon_min_equiv_shift_const --> to
  8.52 <!-- claim: recon_beta_over_1_5_shift_const -->).

- 2026-12-23: stated "constant-Nu model of the paper's parametric figures" for a shift of
  2.86 <!-- claim: equiv_shift_const_over_claim_at316 --> times the claim at a 316 degC inlet. That is the square-channel
  value of Fig. 2 only; the constant round-tube value of Figs. 3 to 5 gives a shift of
  2.6 <!-- claim: fig_shift_round_at316 --> to 3.1 <!-- claim: equiv_shift_round_at316 --> degC, the same as the Grigull-Tratz correlation
  within the two sets of groups (2.4 <!-- claim: fig_shift_GT_at316 --> to
  2.9 <!-- claim: equiv_shift_GT_at316 --> degC).
- 2026-12-23: stated that the Grigull-Tratz correlation "closes most of the gap".
  At a 316 degC inlet the constant round-tube value gives 2.6 <!-- claim: fig_shift_round_at316 --> to
  3.1 <!-- claim: equiv_shift_round_at316 --> degC and the correlation 2.4 <!-- claim: fig_shift_GT_at316 --> to
  2.9 <!-- claim: equiv_shift_GT_at316 --> degC, so most of the gap to the square-channel value
  (5.0 <!-- claim: fig_shift_const_at316 --> to 5.7 <!-- claim: equiv_shift_const_Nu_at316 --> degC) is channel shape;
  the correlation matters at higher inlet temperatures.
- 2026-12-23: stated "The cause the text gives is not the cause." The paragraph of the paper that
  names the point of zero flux gives the mechanism itself, in the signs of the gradient and of the
  temperature difference, and its Fig. 8 draws the zero (0.0286 <!-- claim: read_nu_zero_case2 -->) and the pole
  (0.0319 <!-- claim: read_nu_branch_top_X -->) apart.
- 2026-12-23: stated that the gap between the paper's two light-off windows was "reproduced to" a small
  fraction of a degree. The paper's temperatures are sampled cases and allow any gap from
  -23 <!-- claim: window_gap_min_C --> to +12 <!-- claim: window_gap_max_C --> degC.
- 2026-12-23: stated "'Adequate' is a property of the Fig. 12 procedure". The paper's Conclusions
  (p. 483) rate the model with a constant Nusselt number as quantitatively similar to the 2-D one, and
  the models with the analytical Nusselt numbers as in very good agreement with it.

- 2026-12-22: stated that neither of the two groups can be recovered from the paper and
  that it prints one fact touching them. Its Figs. 2 and 3 fix both
  (424 <!-- claim: fig_dTad_K --> K and $\beta$ times
  1.16 <!-- claim: fig_beta_factor -->), p. 478 states two more operating points, and Fig. 1
  contradicts Figs. 2 and 3 by a factor 63 <!-- claim: fig1_beta_over_fig_beta --> in $\beta$.
- 2026-12-22: stated that the paper's own runs carry the square-against-round mismatch,
  with Nu = 3.608 <!-- claim: paper_Nu_used_1D --> in Figs. 2 to 6. Figs. 3 to 5 run other
  Nusselt numbers too, and the only figure that compares the two models, Fig. 12, is round against round.

## Cite the source, not this page

Heck, R. H., Wei, J. & Katzer, J. R., *Mathematical Modeling of Monolithic
Catalysts*, AIChE Journal **22**(3) 477-484 (1976), doi:10.1002/aic.690220310.

Shah and London (1971), Voltz et al. (1973) and Grigull and Tratz (1965) were
not consulted; all three are used exactly as Heck et al. reprint them.
