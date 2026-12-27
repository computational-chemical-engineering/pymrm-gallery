# A3.12: Yagi–Kunii effective thermal conductivity

**Equation (15) of Yagi and Kunii predicts the stagnant conductivity `ke0` of a packed bed
from four mechanisms: conduction through the solid, in series with the gas film and the
solid-to-solid radiation at the contacts, plus radiation from void to void. With the film
thickness `phi` read from the authors' own Figures 9 and 10, and line A of Figure 9 assigned by
this page to the granular solids, it returns the calculated column of their Table 3 to a mean of
3.5 <!-- claim: table3_lines_vs_calcd_mean_abs_pct --> %; that column itself lies
15.3 <!-- claim: paper_calcd_vs_exp_mean_abs_pct --> % from the measurements in the same table on average, and
52.0 <!-- claim: paper_calcd_vs_exp_worst_abs_pct --> % at worst. Table 3 cannot test the term for radiation
from solid to solid, which carries at most 5.3 <!-- claim: table3_hrs_share_max_pct --> % of `ke0`
on its rows with a measurement and a particle diameter. The iron spheres of Figure 13 do
need that term, provided `beta` stays at or below 1, the paper's own bound. The authors'
data reduction plots a bed of iron spheres that obeys Equation (15) exactly
6.2 <!-- claim: reduction_bias_min_pct --> % to 7.6 <!-- claim: reduction_bias_max_pct --> % too high at the temperature drops of Figure 12.**

A packed bed conducts heat by several routes at once. Equation (15) puts conduction through
the solid in series with two parallel paths at the contact points, the thin gas film and
radiation from solid surface to solid surface, and adds radiation from void to void. Once gas
flows, Equation (6) adds lateral mixing, after Ranz. The authors start from earlier theoretical
studies and say that their equations are simpler (page 373). `A3.13` treats the formula of
Zehner and Schlünder, which has a unit cell.

- **Structures:** `S6` (cylindrical `nu=1` radial conduction, for the apparatus)
- **Reference:** Yagi & Kunii (1957), *AIChE J* **3**(3) 373–381,
  doi:10.1002/aic.690030317
- **Runtime:** ~25 s

## Three kinds of result, kept apart

The paper contains theory, *other people's* data re-analysed, and the authors' own
measurements. The page labels each:

| | where | label |
|---|---|---|
| Equations (1)–(19) | pages 374–376 | reproduced, cross-checked against their own printed limits |
| Table 1 (twenty flow studies) and Table 3 (twenty stagnant rows) | pages 373, 377 | third-party measurement + the authors' reduction of it |
| iron spheres, porcelain, cement clinker, firebrick, Raschig rings, 0–1000 °C | **Figures 13–17, the plotted points** | Figure 13 *read*, two readings agree, not reviewed by a maintainer; Figures 14–17 **not read** |
| the authors' lines for `phi` | Figures 9 and 10 | *read*: line ends, used to recompute Table 3 |
| the smooth **theoretical** lines in those same figures | Figures 13–17 | *read*: the authors' computed output, 17 curve-end values, used as a reproduction check |
| the endpoints of Figure 12's five temperature profiles | page 378 | *read*: 10 values off a labelled ordinate, to fix the Δt the apparatus ran |

## The finding

**Solid-to-solid radiation, Eq. (7), cannot be tested on the only table of numbers in the
paper.** The paper names it as important for the iron spheres; for the poor conductors
above `400 °C` it names void-to-void radiation, Eq. (8). At 800 °C leaving out `h_rs`
loses 40 <!-- claim: iron_hrs_share_800C_pct --> % of `ke0` for the iron spheres and
1.0 <!-- claim: others_hrs_share_800C_min_pct --> to 19 <!-- claim: others_hrs_share_800C_max_pct --> % for the
other packings of `2.6 mm` and more, where leaving out `h_rv` loses
42 <!-- claim: others_hrv_share_800C_min_pct --> to 86 <!-- claim: others_hrv_share_800C_max_pct --> %.

**Table 3 is a prediction as far as `phi` is concerned, and it can be recomputed.** `phi`, the effective contact-film
thickness, is not free: the authors took it from other beds (Table 2) as a function of
voidage (Figure 9) and of the gas (Figure 10). With line B for spheres and cylinders,
as the paper says, and for pellets, and line A for granular solids, which is this page's
assignment, Eq. (15) or (16) returns the calculated column to a mean of
3.5 <!-- claim: table3_lines_vs_calcd_mean_abs_pct --> %, a median of
2.3 <!-- claim: table3_lines_vs_calcd_median_abs_pct --> % and a worst of
15.2 <!-- claim: table3_lines_vs_calcd_worst_abs_pct --> % (the larger Celite bed). On the rows with a
measurement and a diameter the solid-to-solid term is then
0.16 <!-- claim: table3_hrs_share_min_pct --> to 5.3 <!-- claim: table3_hrs_share_max_pct --> % of `ke0`. The mean
deviation from the measurements is 11.8 <!-- claim: table3_lines_vs_exp_mean_abs_pct --> % with it and
12.0 <!-- claim: table3_lines_no_hrs_vs_exp_mean_abs_pct --> % without it; without `h_rv` it is
18.5 <!-- claim: table3_lines_no_hrv_vs_exp_mean_abs_pct --> %.

**Fitting `phi` row by row would hide the term as well.** `h_rs` enters only through the
sum `1/phi + Dp·h_rs/kg`. Deleting one term at a time and re-solving for `phi` on the
Table 3 rows that carry a particle diameter:

| term deleted | rows `phi` can no longer match | worst shortfall | largest `phi` it demands |
|---|---|---|---|
| solid-solid radiation, Eq. (7) | 0 <!-- claim: delete_hrs_rows_unmatched --> | none | 0.054 <!-- claim: delete_hrs_max_phi_needed -->, no row above Table 4's highest value |
| void-void radiation, Eq. (8) | 2 <!-- claim: delete_hrv_rows_unmatched --> | 14.2 <!-- claim: delete_hrv_worst_shortfall_pct --> % | |
| solid conduction, `gamma(kg/ks)` | 0 <!-- claim: delete_gamma_rows_unmatched --> | none | 0.42 <!-- claim: delete_gamma_max_phi_needed -->: 12 <!-- claim: delete_gamma_rows_phi_above_printed --> rows above every printed value, 2 <!-- claim: delete_gamma_rows_off_fig9_axis --> off Figure 9's axis |
| *control:* numerator halved | 6 <!-- claim: delete_control_beta_half_rows_unmatched --> | 46.7 <!-- claim: delete_control_beta_half_worst_shortfall_pct --> % | |

Deleting Eq. (7) entirely and re-solving for `phi` reproduces every printed
calculated value to round-off (below 1e-13 <!-- claim: delete_hrs_exact_reproduction_resid -->),
with a `phi` of 0.0075 <!-- claim: delete_hrs_min_phi_needed --> to 0.054 <!-- claim: delete_hrs_max_phi_needed -->,
the span the undeleted equation needs as well (0.0077 <!-- claim: phi_implied_dp_rows_min --> to
0.058 <!-- claim: phi_implied_dp_rows_max -->). In both cases 7 <!-- claim: phi_implied_rows_below_printed --> rows lie
below Table 4's lowest value. The control shows the test is not blind. **`gamma`, by
contrast, is identifiable**: it looks degenerate only if the search may run to `phi = 1`,
a "film" as thick as the particle.

**Figure 13 does need the term, through the bound on `beta`.** A temperature sweep alone
does not separate `h_rs` from `phi`: for a well conducting solid the equation without
`h_rs` gives the same curve with `beta` and `phi` both divided by `eps`. Fitted to the
measured points of the iron spheres, both forms scatter by
5.5 <!-- claim: fig13_hrs_rms_pct --> % (rms), but without `h_rs` the fit needs `beta` =
1.88 <!-- claim: fig13_no_hrs_beta -->, where the paper allows "between 0.82 and 1.0". With `beta` at most 1
the scatter is 14.0 <!-- claim: fig13_no_hrs_beta_capped_rms_pct --> %. The fit takes `p = 1` and a
`phi` that does not change with temperature.

## Agreement

| check | result |
|---|---|
| Eq. (16) = Eq. (15) with `h_r = 0`, `gamma = 1` | below 1e-13 <!-- claim: V1_identity_eq16_from_eq15 --> over random draws |
| Eq. (14) = the `kg → 0` limit of Eq. (13) | residual vanishes as `O(kg)`, order 1.0000 <!-- claim: V2_eq14_limit_order --> |
| Eq. (13) rebuilt from the Eqs. (9) to (12) network | below 1e-13 <!-- claim: V3_eq13_from_network --> |
| Eq. (19)'s constant `0.743`, from the closed form with `2*pi*l` and the paper's `2.3` for `ln 10` | +0.048 <!-- claim: eq19_constant_2pi_vs_printed_pct --> %: the printed value to three digits |
| the same from a pymrm `nu=1` annulus solve, which carries `ln` exactly | +0.16 <!-- claim: V4_pymrm_constant_vs_printed_pct --> %: the paper's own rounding of `ln 10` to `2.3` |
| Table 4's `ks/kg = 4.48` from its own `ks` and the printed `kg(400 °C)` | -0.13 <!-- claim: table4_ks_over_kg_roundtrip_pct --> % |
| **Eq. (15) vs the ends of the paper's own printed theoretical curves, Figs. 13 to 17** | **mean 2.4 <!-- claim: fig13to17_curve_ends_mean_abs_pct --> %, worst 4.2 <!-- claim: fig13to17_curve_ends_worst_abs_pct --> %**, all 14 <!-- claim: fig13to17_curve_ends_positive_count --> deviations positive |
| Table 3, the measured rows vs the paper's calculated column | mean \|dev\| 15.3 <!-- claim: paper_calcd_vs_exp_mean_abs_pct --> %, mean dev -3.5 <!-- claim: paper_calcd_vs_exp_bias_pct --> % with a standard error of 5.5 <!-- claim: paper_calcd_vs_exp_bias_se_pct --> %, worst 52.0 <!-- claim: paper_calcd_vs_exp_worst_abs_pct --> % |
| Table 1's intercept vs Table 3's `Exp.`, five <!-- claim: table1_vs_table3_daggered_rows --> shared references | 8.8 <!-- claim: table1_vs_table3_exp_max_abs_pct --> % worst, but identical on 3 <!-- claim: table1_vs_table3_identical_rows -->, see below |

Three stated conclusions reproduced from printed parameters: radiation reaches half
of `ke0` at 461 °C <!-- claim: radiation_half_temp_iron_sphere_C --> (iron
spheres) and 233 °C <!-- claim: radiation_half_temp_firebrick_sphere_C_ks_over_kg_const -->
(insulating firebrick with the constant `ks/kg` that Table 4 prints; 265 °C <!-- claim: radiation_half_temp_firebrick_sphere_C -->
with `ks` held at 0.20) against the paper's "higher
than 400 °C"; `0.18 mm` cement clinker varies 9.5 <!-- claim: fine_clinker_spread_pct_200_1000C --> %
over `200 to 1000 °C` against 154 <!-- claim: coarse_clinker_spread_pct_200_1000C --> %
for the 5 mm grade ("nearly constant for particles smaller than 0.35 mm"); randomly
packed Raschig rings run 12.9 <!-- claim: raschig_random_over_regular_min_pct --> %
to 24.4 <!-- claim: raschig_random_over_regular_max_pct --> % above regularly
packed ("about 20 % greater"). No parameter was fitted by
regression; the authors chose `beta` with the data in hand.

**The one comparison that is not what it looks like.** Table 3 daggers all five of the
shared references as "Extrapolated values, `N_ReM → 0`", so its `Exp.` column and
Table 1's intercept are *the same quantity*: the authors' own zero-flow extrapolation
of the same third-party flow experiments. Three of the five agree exactly because
they are one number printed twice. The page keeps the comparison as a transcription
and internal-consistency check and labels it as one.

## Two printed defects, both proved from the paper's own results

- **Equation (17) is a factor of two low.** It sets `pi*l` where the steady
  cylindrical solution requires `2*pi*l`. The paper's own Eq. (19) constant, `0.743`,
  proves it: the printed form gives 2.00095 <!-- claim: eq17_as_printed_over_eq19_ratio -->
  times that. Anyone re-deriving the reduction from Eq. (17) would report every `ke0`
  twice too large. Eq. (19) itself is right, so no measurement in the paper is
  affected.
- **`gamma = 1.2 mm/9.0 mm` is printed as `0.0134`**, ten times too small for that
  ratio. Table 4 carries the ratio, so the paper's own calculations are unaffected;
  using the decimal shifts `ke0/kg` of the regularly packed rings by
  +9.2 <!-- claim: gamma_printed_decimal_cost_at_400C_pct --> % at 400 °C.

## What pymrm adds

The correlation is algebra and needs no solver. pymrm's operators earn their place in
the *apparatus*: the cylindrical annulus with `nu=1`, solved with a temperature-
dependent conductivity by `pymrm.newton`, wall values read with
`compute_boundary_values`, and the heat rate put on a cell ladder. The reduction bias itself
also follows from a closed form; the solve confirms it and gives the profile.

- **The reduction formula is biased against its own model, by an amount that depends on the
  bed.** The conductivity Eq. (19) returns is the average of `ke0` uniform in
  **temperature**. The authors plot it at the **volume** mean of a profile they take as
  straight, which lies 0.599 <!-- claim: tm_fraction_straight --> of the drop below the hot face. At the
  five temperature drops Figure 12 shows, 195 <!-- claim: fig12_dT_min_C --> to
  260 <!-- claim: fig12_dT_max_C --> °C, a bed of iron spheres that obeys Eq. (15) exactly plots
  6.2 <!-- claim: reduction_bias_min_pct --> % to 7.6 <!-- claim: reduction_bias_max_pct --> % above the Eq. (15) curve. The `0.18 mm` clinker plots 1.5 <!-- claim: reduction_bias_fine_clinker_min_pct --> % to 3.1 <!-- claim: reduction_bias_fine_clinker_max_pct --> % above it and the
  insulating firebrick 8.3 <!-- claim: reduction_bias_firebrick_min_pct --> % to 11.5 <!-- claim: reduction_bias_firebrick_max_pct --> %. With the volume mean of the solved profile instead of the
  straight one, the iron spheres would read
  9.8 <!-- claim: reduction_bias_solved_tm_min_pct --> % to 11.5 <!-- claim: reduction_bias_solved_tm_max_pct --> %.
  The 400-cell value is within 1e-3 <!-- claim: reduction_bias_grid_error_n400 -->
  percentage points of its Richardson limit.
- **"Nearly straight" is a measurement, and it cuts one way harder than the other.**
  A constant-conductivity annulus at this bore ratio departs from a straight line by
  0.137 <!-- claim: nonstraightness_constant_k --> of the temperature drop; with
  `ke0(T)` from Eq. (15) it still departs by up to 0.083 <!-- claim: nonstraightness_varK_at_fig12_max -->
  at the drops Figure 12 shows, straighter by a factor of only 1.66 <!-- claim: straightness_factor_at_fig12_min -->
  at the worst of them. So the remark is strong evidence *against* a constant
  conductivity and only partial evidence *for* Eq. (15). It assumes that the unlabelled
  abscissa of Figure 12 is the radius, as the authors' use of it implies.

## Caveats

- **`h_rs` rests on one figure and one bound.** The evidence is the iron spheres of
  Figure 13 with `beta` at most 1. The points were read here twice and not reviewed by a
  maintainer. With `phi` from the authors' lines Table 3 supports `h_rv`; the evidence for it in poor conductors
  above 300 °C is in Figures 14 to 17, which this page does not read.
- **The emissivity `p` is never printed in the paper.** `p = 1` is assumed. The
  curve-end comparison is the only quantitative evidence about it. At `p = 1` every
  deviation is positive, the mean 2.4 <!-- claim: fig13to17_curve_ends_mean_abs_pct --> %
  has a standard error of 0.35 <!-- claim: fig13to17_curve_ends_se_pct --> % (the 14 ends treated as independent), and 4 <!-- claim: fig13to17_within_reading_error_p10 -->
  of the readings lie within their own reading error (the sidecar's `+-0.15` in
  `ke0/kg`, on average 1.30 <!-- claim: fig13to17_reading_error_mean_pct --> % of a
  reading). The mean deviation is zero at `p` = 0.935 <!-- claim: fig13to17_p_zero_mean_dev -->,
  and between 0.899 <!-- claim: fig13to17_p_zero_offset_lo --> and 0.970 <!-- claim: fig13to17_p_zero_offset_hi -->
  if every reading carries one offset of up to `+-0.15`; at `p = 0.9` it is -1.28 <!-- claim: fig13to17_mean_dev_pct_at_p09 --> % with 9 <!-- claim: fig13to17_within_reading_error_p09 -->
  readings within their reading error, and at `p = 0.8` it is -4.92 <!-- claim: fig13to17_mean_dev_pct_at_p08 --> %.
  Only a large emissivity deficit is excluded. At `p = 1` both
  radiation coefficients collapse to the same `0.1952(T/100)³`, so every other number
  on the page is blind to the emissivity structure of Eqs. (7) and (8); three break
  rows exist for exactly that.
- **Line A of Figure 9 is assigned to the granular solids of Table 3 by this page.** The paper
  does not say what line A is for. The assignment rests on the calculated column itself: on
  the granular rows the mean deviation is
  1.9 <!-- claim: table3_granular_line_a_mean_abs_pct --> % with line A and
  13.8 <!-- claim: table3_granular_line_b_mean_abs_pct --> % with line B. For their own porcelain
  granules and cement clinker the authors used line B (footnote of Table 4). With line B on
  every row the mean deviation is 10.0 <!-- claim: table3_line_b_all_rows_mean_abs_pct --> % instead of
  3.5 <!-- claim: table3_lines_vs_calcd_mean_abs_pct --> %. The `phi` inferred row by row spans a factor
  of 7.56 <!-- claim: phi_implied_spread_at_eps040 --> at `eps = 0.40`; that is mostly error
  amplification, because `kg/ks` dominates the resistance of the poor conductors.
- **Not for `ks` below about 5.0 <!-- claim: hs_bound_ks_over_kg_eps040 --> times `kg` at `eps = 0.40`, or
  7.5 <!-- claim: hs_bound_ks_over_kg_eps054 --> times at `eps = 0.54`.** The conduction part of Eq. (15) then lies below
  the lower Hashin-Shtrikman bound for an isotropic bed. These limits are for air with `phi` of Table 4 (line B), and they
  rise with `phi`: 5.9 <!-- claim: hs_bound_line_a_eps040 --> and 10.5 <!-- claim: hs_bound_line_a_eps054 --> with line A, and
  8.9 <!-- claim: hs_bound_hydrogen_eps040 --> for hydrogen with line B at `eps = 0.40`. Eq. (15) has no conduction through the open void: for
  `ks = kg` it gives 0.58 <!-- claim: ks_equals_kg_ratio_eps040 --> at `eps = 0.40` instead of 1.
- **For insulating firebrick, Table 4's printed `ks/kg = 4.48` is the input the
  authors used, not its `ks = 0.20`.** The table prints "const." with the ratio. Holding `ks` misses their own Figure 16 curve
  ends by 37.2 <!-- claim: firebrick_curve_ends_mean_abs_pct_ks_const --> % on
  average; holding the ratio, by 3.5 <!-- claim: firebrick_curve_ends_mean_abs_pct_ratio_const --> %.
- **Ranz (1952) is cited, not consulted.** It is not on disk; nothing about it is
  written from memory.

## What the break table cannot detect

Every row of the break table perturbs an input and watches a claim fail, so **none of
them can catch a baseline that is wrong rather than insensitive**. The three exact
agreements above are the example. The defence is the one number computed a second,
independent way: Eq. (15) against the ends of the paper's own printed theoretical
curves.

## Corrections

- 2026-11-09: said of the curve-end comparison that it was "consistent with `p = 1` (+2.4 % mean) and equally with `p = 0.9` (−1.3 %), inconsistent with `p ≲ 0.8` (−4.9 %)",
  and the notebook that the deviations were "well inside it once the ±0.15 reading
  error is allowed for". Measured against the sidecar's reading error, only 4 <!-- claim: fig13to17_within_reading_error_p10 -->
  of the readings at `p = 1` lie within it, all 14 <!-- claim: fig13to17_curve_ends_positive_count -->
  deviations are positive, and the mean of 2.4 <!-- claim: fig13to17_curve_ends_mean_abs_pct --> %
  has a standard error of 0.35 <!-- claim: fig13to17_curve_ends_se_pct --> % (the 14 ends treated as independent). The mean
  deviation is zero at `p` = 0.935 <!-- claim: fig13to17_p_zero_mean_dev -->, and between
  0.899 <!-- claim: fig13to17_p_zero_offset_lo --> and 0.970 <!-- claim: fig13to17_p_zero_offset_hi -->
  if every reading carries one offset of up to `+-0.15`; only a large emissivity
  deficit is excluded.
- 2026-11-09: said "The variable-`k` annulus solve is n-limited." and that "the fixed
  point does not reach tolerance at `n = 1200` without relaxation". The fixed point
  contracts by a factor of at most 0.174 <!-- claim: picard_n1200_contraction_max -->
  per sweep at 1200 cells, as fast as the 0.175 <!-- claim: picard_contraction_max -->
  at 400 cells. What stops it is the stopping rule: its step settles at about 7e-10 <!-- claim: picard_n1200_stall_step_C -->
  degC, the round-off of the linear solve on that grid, and never falls to the
  `1e-10` degC it asks for; with a `1e-8` degC rule it converges at 1200 cells in 10 <!-- claim: picard_n1200_sweeps --> sweeps. The page now solves the
  nonlinear annulus with `pymrm.newton` and keeps the fixed point as a second route,
  which agrees with Newton to 1e-11 <!-- claim: picard_vs_newton_max_dT --> of the
  temperature drop.
- 2026-12-22: said "The reduction formula is biased against its own model, by about ten per cent",
  with "+9.8" % to "+11.5" % at the drops of Figure 12. That used the volume mean of the solved
  profile. The authors use the volume mean of a profile taken as straight; with it the bias
  for iron spheres is 6.2 <!-- claim: reduction_bias_min_pct --> % to 7.6 <!-- claim: reduction_bias_max_pct --> %.
- 2026-12-22: said "If you re-use Figures 13 to 17 as data, subtract about
  ten per cent for the reduction bias." The offset depends on the packing: 1.5 <!-- claim: reduction_bias_fine_clinker_min_pct --> % to 3.1 <!-- claim: reduction_bias_fine_clinker_max_pct --> % for the
  `0.18 mm` clinker, 8.3 <!-- claim: reduction_bias_firebrick_min_pct --> % to 11.5 <!-- claim: reduction_bias_firebrick_max_pct --> % for the insulating firebrick.
- 2026-12-22: said "Table 3's calculated column cannot be reproduced from printed material" and
  called the comparison "weak by construction" because `phi` was free per row. `phi` comes from
  Figures 9 and 10 (line A for granular solids is this page's assignment), that is from other
  beds, and with the lines of those figures the column is
  reproduced to a mean of 3.5 <!-- claim: table3_lines_vs_calcd_mean_abs_pct --> %.
- 2026-12-22: called the Raschig-ring ratio "a genuine prediction". The authors chose `beta` for
  the rings with the data in hand (page 379 calls the value assumed).
- 2026-12-22: said of Figure 12 that "no reading of the figure's abscissa changes it". On a
  logarithmic radius axis a constant conductivity would be a straight line.
- 2026-12-22: said that Eq. (7) can be deleted "with a `phi` that stays inside Table 4's printed band".
  7 <!-- claim: delete_hrs_rows_phi_below_printed --> rows need a `phi` below Table 4's lowest value; none
  needs one above its highest.
- 2026-12-22: said of solid-to-solid radiation that "it is the radiation term the paper's central claim rests on".
  For poor conductors above `400 °C` the paper names void-to-void radiation; it names
  solid-to-solid radiation for the iron spheres.
- 2026-12-22: said "What breaks the degeneracy is temperature". A temperature sweep alone does
  not; the paper's bound on `beta` does, since without `h_rs` the iron spheres need `beta` =
  1.88 <!-- claim: fig13_no_hrs_beta -->.
- 2026-12-22: gave Table 4's values of `phi` as "the defensible source" without saying that they
  hold for air. Figure 10 raises them by a factor 2.0 <!-- claim: fig10_factor_H2 --> for hydrogen.

- 2026-12-27: the title and the description called the conductivity a sum of five mechanisms, lateral
  mixing among them. Equation (15) has four, solid conduction stands in series with the gas film and the
  solid-to-solid radiation, and lateral mixing is the separate flow term of Equation (6).
- 2026-12-27: the notebook said of the mechanisms that the authors' "contribution was to write them down as a sum
  instead of a fitted lump". The paper names earlier theoretical studies as its basis and calls its own equations simpler.
- 2026-12-27: the advice for a granular solid was to "compute with both lines and take the difference as the uncertainty". Only
  1 <!-- claim: granular_exp_between_lines_rows --> of the ten measurements lies between the two results.
- 2026-12-27: the notebook called the flow term of Eq. (6) "the same lateral-mixing physics" that A2.5 treats as axial
  dispersion. It is mixing across the flow, with a Péclet number of 7 to 10 instead of 2.
- 2026-12-27: the notebook said that `ke` of this page is the radial coefficient of D1.1. That page takes its
  value from its textbook.
- 2026-12-27: gave 265 °C as the temperature at which radiation carries half of `ke0` for the insulating
  firebrick. That holds `ks` at 0.20; with the constant `ks/kg` that Table 4 prints it is
  233 °C <!-- claim: radiation_half_temp_firebrick_sphere_C_ks_over_kg_const -->. The data file gave the word "const." to `ks`.

## Reuse

Take `phi` from the authors' lines. In air Table 4 prints, all from line B, `0.034` at
`eps = 0.40`, `0.040` at `0.43`, `0.050` at `0.50` and `0.060` at `0.54`, for spheres and
cylinders and also for porcelain granules and cement clinker. The calculated values of
Table 3 for sand, coal, broken solids and the glass of reference 13, whose shape is not printed,
fit the higher line A instead; the glass spheres of reference 14 fit line B. For a granular
solid compute with both lines, but do not take their difference as the uncertainty. On the ten
granular rows of Table 3 that have a measurement, line B gives
4 <!-- claim: granular_line_b_over_a_min_pct --> to 23 <!-- claim: granular_line_b_over_a_max_pct --> % more than
line A, and only 1 <!-- claim: granular_exp_between_lines_rows --> measurement lies between the two. The mean
deviation from the measurements is 18 <!-- claim: granular_line_a_vs_exp_mean_abs_pct --> % with line A and
26 <!-- claim: granular_line_b_vs_exp_mean_abs_pct --> % with line B, the largest
51 <!-- claim: granular_line_a_vs_exp_worst_abs_pct --> and
56 <!-- claim: granular_line_b_vs_exp_worst_abs_pct --> %. Table 3 does not decide between the lines: for
porcelain granules and cement clinker the authors use line B. **These values are for air.** Figure 10 gives the correction
for another fluid, about `kg/k_air` to the power 0.35 <!-- claim: fig10_exponent -->: a factor
2.0 <!-- claim: fig10_factor_H2 --> for hydrogen and 3.0 <!-- claim: fig10_factor_water --> for water. Steel spheres in
hydrogen, without radiation, come out a factor 1.9 <!-- claim: steel_H2_air_phi_over_fig10_phi --> too high
with the value for air.

Do not subtract one number from Figures 13 to 17 for the reduction bias. Compute it for the
bed and the drop in question with `reduction_bias_pct` of `model.py`, with `kfun` the conductivity
`ke0` itself and not `ke0/kg`; its closed form is exact for any drop. The paper does not print the wall
temperatures of the points in those figures.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: all datasets are committed CSVs in `data/`.
