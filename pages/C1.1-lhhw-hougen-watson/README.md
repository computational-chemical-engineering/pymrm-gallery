# C1.1: Langmuir-Hinshelwood-Hougen-Watson kinetics

**Catalog ID:** `C1.1` · **Section:** C · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S1`, `S2` · **Data tier:** 2 (printed experimental tables;
everything is *fit* data, see below)

Hougen and Watson's *Chemical Process Principles*, Part Three (1947), writes
the rate of a catalytic reaction as a kinetic term times a driving force over
an adsorption group, and works one example in full: 18 rival rate laws fitted
by least squares to 40 measured rates of codimer hydrogenation over nickel at
200 to 325 °C. The book keeps two of them, which differ in whether hydrogen
adsorbs as molecules or as atoms, because each of the others has a fitted
constant that is negative, or that is not zero where the mechanism demands
zero. **Refitted to the rates themselves, these 40 runs do not separate the
two: their mean deviations differ by 0.36 <!-- claim: discrim_d_vs_h_gap_pct_points --> percentage points with a standard
error of 0.58 <!-- claim: discrim_d_vs_h_gap_se_pts -->, so the choice of the molecular form rests on the book's
chemical argument that the reaction needs no dissociation of hydrogen.** To use
the result, take the constants from the book's Table G: the final
equation (q) misprints one entropy, which makes the product's adsorption constant
22 <!-- claim: eqq_KS_low_pct --> % too low. The data and their interpretation come from Tschernitz et al.
(1946), as the book states.

Source: O. A. Hougen & K. M. Watson, *Chemical Process Principles, Part Three:
Kinetics and Catalysis*, John Wiley & Sons (1947), Chapter XIX, Illustration 2
(book pp. 943-958), whose data and interpretation the book takes from
Tschernitz, Bornstein, Beckmann & Hougen (*Trans. AIChE* **42**, 883, 1946, not
consulted; the book reprints the data in full).

The source is a book with no DOI, held as the combined volume (PDF page = book
page + 16), identified from its own title and imprint pages. Its scan is
150 ppi, so every numeral was read from cropped native-resolution enlargements
and the text layer was never trusted for a digit.

## What the page shows

- **The transcription is proven, not asserted.** The book prints its own
  least-squares sums for the 200 °C block; the transcribed columns reproduce
  the three linear sums to at most 1e-9 <!-- claim: tableA_linear_psum_max_abs --> (digit for digit) and the product sums
  within at most 1 <!-- claim: tableA_product_psum_max_half_units --> half-unit of the printed last digit.
- **The book's estimation reproduces.** Mechanism d's constants at 200 °C by
  two independent routes (transcribed data, and the printed normal equations)
  agree to 0.0063 <!-- claim: mechd_200C_two_routes_max_rel --> relative; the book's average deviation recomputes to
  8.42 <!-- claim: tableC_avg_abs_pct --> % against its printed "8.44".
- **A worksheet slip in the printed tables, diagnosed.** The c and g/m families of Table D
  descend from one corrupted Σ(R·pS) entry: two independent printed rows imply
  the same wrong value (685 <!-- claim: DEF_implied_sum_RpS_c_row --> against the data's 278 <!-- claim: DEF_data_sum_RpS -->) to 0.011 <!-- claim: DEF_corrupted_sum_two_witness_gap_rel -->
  relative. The joint acceptance verdict survives it.
- **A misprint in the final equation, adjudicated.** Eq. (q) prints
  ΔS_S = -30.96 where Table G prints -30.46; the book's own K_S row decides
  for Table G (0.025 <!-- claim: KS_row_rms_rel_tableG_dSS --> rms against 0.236 <!-- claim: KS_row_rms_rel_eqq_dSS -->). Typing equation (q)
  costs 22 <!-- claim: eqq_KS_low_pct --> % of K_S.
- **The discrimination question, answered with standard errors.** The book's
  test of the constants gives {d, h} at every threshold swept (1 to 10 % of the
  largest constant), but fit quality separates little: d and h are 0.36 <!-- claim: discrim_d_vs_h_gap_pct_points --> points apart with a paired standard
  error of 0.58 <!-- claim: discrim_d_vs_h_gap_se_pts -->, the best rejected mechanism trails by 2.7 <!-- claim: discrim_third_best_gap_pct_points --> points with a
  standard error of 2.2 <!-- claim: discrim_third_best_gap_se_pts -->, and 3 <!-- claim: nls_unresolved_from_best --> mechanisms lie within two standard errors
  of the best fit. The two laws are close (noiseless h-rates are fitted by mechanism d to
  3.6 <!-- claim: discrim_power_d_fits_exact_h_pct --> %), and the scatter hides the difference. The printed constants of h miss the 200 °C rates by
  32 <!-- claim: mechh_printed_rate_dev_pct_200C --> %, but one sum in the worksheet of h is too high; the same linear fit repeated on the data brings
  them to 15 <!-- claim: mechh_linear_refit_rate_dev_pct_200C --> %. The book's fit-quality ground for choosing d does not survive;
  its chemical argument does.
- **The fitted law in a pymrm bed.** Isothermal plug flow at 200 °C and the top pressure of the data
  (a demonstration: the book's Problem 1 of Chapter XXI is at 150 lb per sq in gauge and 250 and
  350 °F, outside the data, and prints no answer):
  W/F = 106.62 <!-- claim: reactor_WF_extrapolated --> for the conversion of Chapter XXI's Problem 1, extrapolated from a grid ladder with
  observed first order; adaptive quadrature agrees to at most 1e-4 <!-- claim: reactor_WF_richardson_vs_quad_rel -->. Ignoring
  the mole contraction (a fraction 0.42 <!-- claim: reactor_total_flow_contraction --> of the inlet flow) lengthens the bed by a
  relative 0.51 <!-- claim: reactor_naive_fixed_total_bias_rel -->. Beyond a conversion of 0.959 <!-- claim: bed_X_at_lowest_measured_pU -->, a fraction 0.51 <!-- claim: bed_catalyst_fraction_below_lowest_pU --> of
  the catalyst, the codimer pressure is below the lowest one measured at 200 °C.

## What pymrm adds

`pymrm.checks.find_roots` for the rate maximum of eq. (q) (a root of the
analytic derivative of ln r) and for the bed length that reaches the target
conversion; the plug-flow bed of Section 5 (upwind convection assembled once,
`NumJac((n, 3))`, `newton` with the flows bounded below by zero and its success and
the sign of the flows checked, an outflow outlet read by
`compute_boundary_values`) and `observed_orders` for its grid ladder. The
estimation itself (Sections 1 to 3) is NumPy and SciPy, and the page says so.

## Fit vs test

Everything in the source is fitting data: every printed constant was fitted
in the source to the same 40 runs, and no held-out measurement exists. All
agreements on the page are labelled reproduction or internal-consistency
adjudication, never validation. The one synthetic computation (noiseless
h-rates refitted by d, to measure the design's discriminating power) is
labelled as a numerical experiment in the cell that runs it.

## Corrections

- 2026-11-16: stated "So the printed data do discriminate the family shape - dual-site surface control with all three species adsorbed - while genuinely failing to resolve molecular vs atomic hydrogen." The best rejected mechanism, desorption-controlled, trails the best fit by 2.7 <!-- claim: discrim_third_best_gap_pct_points --> points with a paired standard error of 2.2 <!-- claim: discrim_third_best_gap_se_pts -->, and 3 <!-- claim: nls_unresolved_from_best --> mechanisms lie within two standard errors of the best fit. By the paired deviation, fit quality resolves only the forms 1.5 <!-- claim: nls_resolved_ratio_min --> to 3.4 <!-- claim: nls_resolved_ratio_max --> times worse than d; the nested test at 200 °C also resolves the product term (F = 8.4 <!-- claim: nls_noKS_F_200C -->, p = 0.02 <!-- claim: nls_noKS_F_pvalue_200C -->), which the desorption-controlled forms lack.
- 2026-11-16: stated "In each case the recomputation sides with the siblings." By the implied normal-equation sums, only the 275 °C c column is decided, for the siblings' 4.45 (14 <!-- claim: DEF_dup_c275_gap_over_halfunit --> times the shift of half a printed unit); the 325 °C b/q a and c-family a fall below that shift (0.95 <!-- claim: DEF_dup_bq325_gap_over_halfunit -->, 0.42 <!-- claim: DEF_dup_c325_gap_over_halfunit -->).
- 2026-12-23: the bed of `model.py` was offered for reuse with "`newton` with its success checked" as its safeguard. That does not suffice: at 275 °C, 3.5 atm and w = 50 a converged solve could have negative flows and a conversion above 3. The flows are now bounded below by zero and a negative flow raises; the numbers at 200 °C are the same.
- 2026-12-23: stated that the book "rejects sixteen on sign grounds alone". It rejects them because a constant is negative or is not zero where the mechanism demands zero (p. 952).
- 2026-12-23: stated that Fig. 189 draws the maximum of the rate with temperature. It plots only the constants; the book describes the optimum in words (pp. 956 and 958).
- 2026-12-23: stated that the failure to separate d from h "is structural, not a noise problem". On rates without scatter the two forms differ by 2.6 <!-- claim: discrim_noiseless_h_gap_pct_points --> points, against deviations of about 15 % from the measured rates: the scatter of the 40 runs hides the difference.
- 2026-12-23: stated that "Fit quality therefore resolves the product term but not the control step". That compared two different tests: by the paired deviation neither is resolved, and by the nested test at 200 °C the product term is, also when added to c and g (F = 10.2 <!-- claim: nls_KS_added_to_c_F_200C --> and 6.6 <!-- claim: nls_KS_added_to_g_F_200C -->).
- 2026-12-23: credited the estimation, and a "1947 worksheet slip", to the book. The book takes the data and their interpretation from Tschernitz et al. (1946), so the origin of the slip is not known.
- 2026-12-23: stated that Kiani & Wachs (2024) question an "isolated-site picture" and the fitted K_i. They question immobile adsorbates on a regular lattice of adjacent sites, and derive the same squared adsorption group without them.
- 2026-12-23: stated that Chapter XXI "poses exactly this problem" apart from the temperature. Its Problem 1 is also at 150 lb per sq in gauge, about three times the pressure of the data.
- 2026-12-23: the table of Section 4 printed A as -1740. The book prints +1740 (p. 957); the calculations used the right sign.
- 2026-12-23: stated that `C2.1` uses held-out points. It compares with the measurements its constants were fitted to.

## Files

- `index.py` and `index.ipynb`: the page, paired with jupytext (edit `index.py`,
  then `jupytext --sync`).
- `model.py`: the mechanism library, the rate-space fit, eq. (q) and its rate
  maximum, the plug-flow bed and the quadrature; `test_model.py` checks it.
- `data/hougen-watson-1947-*.csv` + `.meta.yaml`: the six transcribed
  tables with provenance, including both printings of every constant the book
  prints twice and the printed intermediates of the estimation.
- `agreement.json`: the claims, written by the last cell, checked by CI.

Runtime: see `meta.yaml` (`runtime_seconds`).
