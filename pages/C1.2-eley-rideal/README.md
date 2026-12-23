# C1.2: Eley-Rideal kinetics: the impact rate law, and the case that the name is wrong

**Catalog ID:** `C1.2` · **Section:** C · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S1` · **Data tier:** 6 (analytical; the source prints no
data, see below)

**Two rate laws compete for a reaction on a catalyst: in the impact (Eley-Rideal) law a
gas molecule strikes an adsorbed one, in the Langmuir-Hinshelwood law both are adsorbed,
and an experiment can tell them apart only at the right concentrations. For noiseless
rates and a tolerance of 16.86 <!-- claim: rate_tolerance_pct --> % in the rate, the reactant that is adsorbed in both laws must be varied by
a factor of 3.9 <!-- claim: wstar_tol169_center3 --> when the range is centred at three times the concentration of maximum rate, and by far
more when it is centred on that maximum. Varying the
other reactant needs only a factor of 2.0 <!-- claim: wpartner_tol169_center1 -->, provided the range is centred where its own
adsorption term equals the rest of the denominator. On the 40 <!-- claim: n_runs_all --> codimer runs of Hougen and
Watson (1947), taken as independent, the impact law misses the measured rates by 7.4 <!-- claim: all_gap_pts -->
percentage points more than the law with both adsorbed (95 % interval 2.0 <!-- claim: all_gap_lo_pts --> to 12.7 <!-- claim: all_gap_hi_pts -->): it makes the
rate proportional to the hydrogen pressure, and the measured rate rises more slowly than that,
which shows in the 12 <!-- claim: n_runs_outside_H_window --> runs with a hydrogen pressure below 0.2 or above 1.0 atm. The name is disputed as well: the
source of this page argues that Langmuir proposed the impact mechanism in 1922, and that
Eley and Rideal studied another one.**

Built from Prins, R., "Eley-Rideal, the Other Mechanism", *Topics in
Catalysis* **61** (2018) 714-721, doi:10.1007/s11244-018-0948-8, a
historical and terminological review whose thesis is that the mechanism
universally called **Eley-Rideal** (a gas molecule colliding with a
chemisorbed one) was proposed by **Langmuir in 1922** and should be called
**Langmuir-Rideal**, while what Eley and Rideal actually studied (1940-41)
is a chemisorbed atom reacting with a *physisorbed* molecule. The page
reports that finding plainly (same class as `B1.4` and `H1.1`), builds the
impact rate law, and contrasts it with the Langmuir-Hinshelwood law
**imported from the published page `C1.1`** rather than re-derived.

- **pymrm:** `pymrm.checks.find_roots` locates every extremum and threshold on
  its physical range (exactly one root required), and pymrm's `newton` on a
  `NumJac((1, 1))` Jacobian is the independent cross-check for the two maxima.
  The page says plainly that pymrm contributes nothing else: the rate laws, the
  fits and the comparisons are NumPy, SciPy and sympy.

## What the page shows

- **Every printed limit of Eqs. (3a)-(3c), derived.** All 11 <!-- claim: printed_limits_agree --> limiting-order
  claims of p. 719 hold; derived symbolically and measured numerically on
  independently coded laws.
- **One printed defect, reported and not repaired.** "The rate of the L-H
  reaction should even reach a maximum for c_A = K_A." [sic] is dimensionally
  inconsistent with the paper's own Eq. (3a); the derived condition
  K_A·c_A = 1 + K_B·c_B is unit-invariant where the printed one moves by λ²
  under a unit rescale. The maximum is the single root of the numeric law on
  its physical range, and agrees with the closed form to at most 1e-8 <!-- claim: maxloc_closed_minus_root_rel -->,
  and with `newton` to at most 1e-6 <!-- claim: maxloc_newton_minus_root_rel -->.
- **The p. 719 paragraph turned into numbers.** The measure is the mean absolute
  deviation of ln r over the window at the best impact-law fit, and the tolerance is
  `C1.1`'s rate-space scatter, 16.86 <!-- claim: rate_tolerance_pct --> %. The chemisorbing species must span a factor
  w* = 39.8 <!-- claim: wstar_tol169 --> (root-found) when the window is centred on the L-H maximum, only
  3.9 <!-- claim: wstar_tol169_center3 --> when it is centred at three times that concentration, and 607 <!-- claim: wstar_tol169_center03 --> at 0.3 times it,
  before the best impact-law fit misses noiseless L-H rates by the tolerance (two optimizer
  routes agree at every centre to at most 1e-6 <!-- claim: wstar_centers_two_routes_rel -->).
  Measure beyond the suspected maximum: there the L-H order becomes negative and the order
  of the impact law cannot. At a rate deviation of 8.44 <!-- claim: codimer_tableC_avg_abs_pct --> %
  the span on the maximum is 11.8 <!-- claim: wstar_tol844 -->. The threshold is a chosen criterion, not a detection limit.
  The 401-point grid sets the third digit: on a much finer grid the span on the maximum is 40.1 <!-- claim: wstar_tol169_grid_refined -->.
- **The colliding species needs the narrower range, if its adsorption term can be made large.** At fixed c_A a span of 2.0 <!-- claim: wpartner_tol169_center1 --> in c_B
  is enough when the window is centred at K_B·c_B = 1 + K_A·c_A, and 24 <!-- claim: wpartner_tol169_center01 --> when it is
  centred at a tenth of that, by the same measure and tolerance.
- **The impact law on the founding LHHW dataset.**
  Hougen & Watson's own mechanism (o) *is* Prins's Eq. (3b) (with the
  product's adsorption term retained). In a numerical experiment, refitted to noiseless
  mechanism-(d) rates over the 1947 design at 200 °C, it misses by 27.4 <!-- claim: lr_o_on_exact_d_mean_pct --> % mean (48 <!-- claim: lr_o_on_exact_d_max_pct --> % worst) at the
  least-squares-optimal fit, the declared protocol; directly minimising the mean
  |Δ| instead gives 22.8 <!-- claim: lr_o_direct_mean_pct --> %. Both exceed the rate-space scatter of 16.85 <!-- claim: codimer_d_scatter_pct --> %. Allow a hydrogen term in the
  first-power denominator (3.3 <!-- claim: lr_oKH_on_exact_d_mean_pct --> %) or hold hydrogen constant (3.2 <!-- claim: lr_o_collapsedpH_mean_pct --> %) and the misfit is
  smaller than the scatter, so what separates the laws here is the span of p_H, a factor
  24 <!-- claim: pH_span_factor -->; at a span of 10.2 <!-- claim: codimer_pH_span_at_scatter --> the misfit equals the scatter. The design also straddles
  the L-H turnover (p_U* = 2.50 <!-- claim: codimer_pUstar_atm --> atm), but that is not what separates them.
- **The measured rates reject the impact law.** Over all 40 <!-- claim: n_runs_all --> runs at the three temperatures
  its mean residual exceeds mechanism (d)'s by 7.4 <!-- claim: all_gap_pts --> points with a standard error of 2.6 <!-- claim: all_gap_se_pts -->
  (95 % interval 2.0 <!-- claim: all_gap_lo_pts --> to 12.7 <!-- claim: all_gap_hi_pts -->); for runs left out of the fit the gap is 7.2 <!-- claim: loo_gap_pts --> with a standard
  error of 3.5 <!-- claim: loo_gap_se_pts -->, just beyond two standard errors. The 40 <!-- claim: n_runs_all --> runs hold 27 <!-- claim: n_conditions --> distinct
  conditions; grouping the repeats raises the standard error of the first gap to 2.8 <!-- claim: all_gap_se_grouped_pts --> and leaves it resolved. Adding a hydrogen term to its denominator at 200 °C lowers the mean residual
  from 26.6 <!-- claim: lr_o_measured_mean_pct --> to 15.4 <!-- claim: meas_oH_mean_pct_200C --> % (F(1, 8) = 17.7 <!-- claim: meas_KH_F_200C -->, p = 0.003 <!-- claim: meas_KH_p_200C -->); at 325 °C p = 0.001 <!-- claim: meas_KH_p_325C -->, and at 275 °C
  p = 0.08 <!-- claim: meas_KH_p_275C -->, not resolved on its own. The evidence sits in the 12 <!-- claim: n_runs_outside_H_window --> runs with a hydrogen pressure outside 0.2 to 1.0 atm:
  without them F is 1.0 <!-- claim: meas_KH_F_200C_mid_pH --> at 200 °C and 0.66 <!-- claim: meas_KH_F_pooled_mid_pH --> pooled over the three temperatures. A power of p_H in the
  numerator of (o), with no hydrogen adsorption and four parameters like (o) + K_H p_H, fits at least as well:
  the pooled sums of squared relative residuals are 1.25 <!-- claim: sse_hpow_pooled --> for the power, 1.47 <!-- claim: sse_oH_pooled --> for the K_H p_H term
  and 1.54 <!-- claim: sse_d_pooled --> for mechanism (d). The data show a hydrogen dependence that the impact law lacks and do not show its form.
  The tests take the runs as independent. This is
  the book's own ground for rejecting (o), whose hydrogen coefficient "should be 0" and
  was not, seen in the fit quality. At 200 °C alone the paired gap is 9.8 <!-- claim: lr_gap_measured_pct_points --> points with a
  standard error of 6.3 <!-- claim: lr_gap_measured_se_pts --> for the 12 <!-- claim: runs_at_200C --> runs, which does not resolve it.
- **Cross-page reconciliation that caught what it should.** The imported
  constants reproduce the book's printed Table C to within one unit of the last
  printed digit on 11 <!-- claim: codimer_Rcalc_rows_within_one_unit --> of the 12 <!-- claim: runs_at_200C --> runs; run 25a is off by 0.503 <!-- claim: codimer_25a_abs_gap -->,
  independently reproducing `C1.1`'s documented digit slip.

## No data, and what that means

The source prints **no measurement, no table and no figure** (checked by
full-text read, page-by-page render inspection, and the image inventory). The
page therefore claims **no experimental validation**: everything is analytical, a labelled
numerical experiment on `C1.1`'s fitted constants, or a comparison of fits to `C1.1`'s measured
rates, which are fit data, as `C1.1`'s own metadata records.

## Corrections

- 2026-11-10: stated that "fit quality alone could have rejected it" (Eq. (3b) on the 1947 design). Fitted to the 12 <!-- claim: runs_at_200C --> measured runs at 200 °C, the impact law's mean residual exceeds mechanism (d)'s by 9.8 <!-- claim: lr_gap_measured_pct_points --> points with a paired standard error of 6.3 <!-- claim: lr_gap_measured_se_pts -->, so fit quality alone does not separate the two laws at two standard errors on these runs.
- 2026-12-22: stated that "the chemisorbing species must span a factor w* = 11.8" "centred on the L-H maximum", in the notebook "the most discriminating placement", and that "width buys nothing without curvature". The maximum is not the most discriminating placement: at the same tolerance the span is 39.8 <!-- claim: wstar_tol169 --> centred on the maximum and 3.9 <!-- claim: wstar_tol169_center3 --> centred at three times it, where the L-H order is negative.
- 2026-12-22: stated the headline span at "the tolerance of the book's own average deviation". That is the deviation of R = sqrt(p_H p_U / r), half the deviation of the rate, while the misfit is a deviation of the rate. The tolerance to compare with is the rate-space scatter of 16.86 <!-- claim: rate_tolerance_pct --> %, for which the span on the maximum is 39.8 <!-- claim: wstar_tol169 -->, not 11.8 <!-- claim: wstar_tol844 -->.
- 2026-12-22: the reuse advice stated that a "span of the colliding partner below" w* "cannot reject the impact law at the book's own fit precision even with noiseless data". w* is the span of the adsorbing species. In the colliding species a span of 2.0 <!-- claim: wpartner_tol169_center1 --> is enough when the window is centred at K_B·c_B = 1 + K_A·c_A, and 24 <!-- claim: wpartner_tol169_center01 --> at a tenth of that.
- 2026-12-22: stated on 2026-11-10 that "fit quality alone does not separate the two laws at two standard errors on these runs". That is true of the paired test on the 12 <!-- claim: runs_at_200C --> runs at 200 °C, but two sharper tests do separate them: over all 40 <!-- claim: n_runs_all --> runs the gap is 7.4 <!-- claim: all_gap_pts --> points with a standard error of 2.6 <!-- claim: all_gap_se_pts -->, and the nested test on the hydrogen term gives p = 0.003 <!-- claim: meas_KH_p_200C --> at 200 °C, where it lowers the mean residual from 26.6 <!-- claim: lr_o_measured_mean_pct --> to 15.4 <!-- claim: meas_oH_mean_pct_200C --> %.

## Files

- `index.py` and `index.ipynb`: the page, paired with jupytext (edit `index.py`,
  then `jupytext --sync`).
- `data/prins-2018-printed-statements.csv` + `.meta.yaml`: every quantitative
  statement the paper prints, with page provenance (all numerics verified on
  render crops).
- Three `C1.1` datasets are loaded cross-page; that page's findings on the exact
  rows used are listed in the notebook's data section.
- `agreement.json`: every number the page states, with how it is checked and the
  break-table row that moves it.

Runtime: about 30 s end to end.
