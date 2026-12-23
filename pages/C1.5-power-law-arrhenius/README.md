# C1.5: Power-law + Arrhenius, what a baseline empirical fit determines

**A fitted rate law is best reported with the rate constant at the reference concentration or temperature where its correlation with the slope (order or activation energy) vanishes; in four fits its logarithm then has a standard error 5.6 <!-- claim: R2_nls_se_ratio_lnk_over_lnkref --> to 177 <!-- claim: R3_melon_se_ratio --> times smaller than that of the usual log prefactor.** For an unweighted Arrhenius line that point is the harmonic mean temperature; for the order in Levenspiel's (1999) Example 3.1 it is 5.9 <!-- claim: R2_nls_Cref_decorrelating_mol_L --> mol/L, not the mean concentration. The factor depends on the design (177 comes from the growing times of watermelons, Problem 2.13, used only for their temperatures, which span a narrow range; two other lines on the page give 2.1 <!-- claim: R2_ex32_loglog_se_ratio --> and 2.5 <!-- claim: R2_fraclife_loglog_se_ratio -->) and, for the order, on the concentration unit. The step is not new: Rawlings and Ekerdt (2025) give it for the Arrhenius law, and for a least-squares line it is algebra. For Example 3.1 the fitted order is 1.46 <!-- claim: R2_nls_n --> with standard error 0.08 <!-- claim: R2_nls_se_n -->, if the rate is a power law.

Levenspiel (1999) fits a power law to a batch table graphically and states that the frequency factor does not affect the temperature sensitivity; Rawlings and Ekerdt (2025, pp. 518-519) call plus/minus limits on the log prefactor and the activation energy misleading, because they hide the strong correlation of the two, and show that referring the rate constant to a mean temperature reduces it. They also fit the order of batch concentration data by nonlinear least squares in Example 9.4 (pp. 537-538), with the charge as a third parameter and plus/minus limits on each; with the charge fitted, Example 3.1 gives an order of 1.47 <!-- claim: R2_c0free_n --> with standard error 0.085 <!-- claim: R2_c0free_se_n -->.

- **Structures:** `S1` (rate law)
- **Reference:** the catalogue gives no citation; the page reads Levenspiel, *Chemical Reaction Engineering*, 3rd ed.,
  Wiley 1999 (Chapters 2 and 3; ISBN 0-471-25424-X), and uses Rawlings and Ekerdt, *Chemical Reactor Analysis and
  Design Fundamentals*, 2nd ed., 5th printing, Nob Hill 2025 (Eq. 5.37, Example 9.1; ISBN 978-0-9759377-2-9) as the
  source of the centring step and as a check; Froment, De Wilde and Bischoff (2011, p. 436) is cited for the same step in a propane-cracking fit by Van Damme et al., which was not consulted
- **Data:** printed tables transcribed from page images; the Example 3.1 points have no source in the book, and the
  problem tables (Problems 2.11 and 2.13) are never treated as kinetics
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In separate fits of the order (one concentration-time table) and of the activation energy (rate constants at several temperatures), there is a reference concentration or temperature at which the log rate constant is uncorrelated with the slope, and its standard error there is smaller than that of the conventional log prefactor.**

No table here varies both concentration and temperature, so the rate constant, the activation energy and the order are never fitted together. The inequality itself is least-squares algebra; the tables give its size.

- Example 3.1 (order from nonlinear least squares, charge exact): 1.456 <!-- claim: R2_nls_n --> with standard error
  0.081 <!-- claim: R2_nls_se_n --> on 4 <!-- claim: R2_nls_dof --> degrees of freedom. The correlation of ln k with
  the order is -0.9837 <!-- claim: R2_nls_rho_lnk_n_molL --> in mol/L and -0.99930 <!-- claim: R2_nls_rho_lnk_n_SI -->
  in SI units. The standard error of ln k is 5.57 <!-- claim: R2_nls_se_ratio_lnk_over_lnkref --> times (26.8 <!-- claim: R2_nls_se_ratio_SI --> in SI) that of ln k_ref at the concentration where the correlation vanishes.
- Rawlings and Ekerdt's design: 0.9867 <!-- claim: R3_re91_rho_lnk0_E -->, ratio 6.16 <!-- claim: R3_re91_se_ratio_lnk0_over_lnkc -->. Problem 2.11 (running speed of ants): 0.99983 <!-- claim: R3_ants_rho_lnk0_E -->, ratio 54 <!-- claim: R3_ants_se_ratio -->. Problem 2.13 (growing time of watermelons): 0.999984 <!-- claim: R3_melon_rho_lnk0_E -->, ratio 177 <!-- claim: R3_melon_se_ratio -->. In these unweighted Arrhenius fits with a common positive error variance, the
  intercept-slope correlation depends only on the abscissae and is invariant to rescaling that variance. The standard-error ratio is 1/sqrt(1-rho^2) <!-- claim: se_ratio_identity_gap --> of the same fit, so each ratio restates its correlation.
- The printed integers of Example 3.1 alone cannot rule out first order if the charge is a rounded reading too: the box test gives 0.571 <!-- claim: R2_n1_minimax_C0exact_mol_L --> mol/L against half a printed unit with it exact, 0.474 <!-- claim: R2_n1_minimax_C0free_mol_L --> with it a rounded reading. A least-squares comparison still rejects first order: with the charge fitted, F(1, 4) = 35 <!-- claim: R2_c0free_F_n1 --> against the free order (p = 0.004 <!-- claim: R2_c0free_p_n1 -->, independent normal errors assumed).
- The ratio is a property of the design and, for the order, of the unit: the log-log lines through Levenspiel's Example 3.2 and fractional-life tables give 2.1 <!-- claim: R2_ex32_loglog_se_ratio --> and 2.5 <!-- claim: R2_fraclife_loglog_se_ratio --> (C in mol/L), and Example 3.1 gives 3.8 <!-- claim: R2_nlslog_se_ratio_lnk_over_lnkref --> instead of 5.6 <!-- claim: R2_nls_se_ratio_lnk_over_lnkref --> when ln C is fitted.
- If the rate is a power law, the order is determined to 0.08 <!-- claim: R2_nls_se_n -->. The concentrations do not show that it is one: kC^2/(1+KC) (Levenspiel's Eq. 59, p. 60, with m = 2, n = 1), also with two constants, leaves a sum of squares of 0.093 <!-- claim: R2_eq59_rss_mol_L2 --> (mol/L)^2 against 0.094 <!-- claim: R2_nls_rss --> for the power law, and its local order runs from 1.27 <!-- claim: R2_eq59_order_10 --> at 10 mol/L to 1.79 <!-- claim: R2_eq59_order_1 --> at 1 mol/L.
- Table 2.1 is reproduced within one half-unit of its last printed digit in 14 <!-- claim: R1_t21_n_within_1hu_codata_27315 -->
  of 16 <!-- claim: R1_t21_n_cells --> cells; 2000 C / 160 kJ/mol is 2.24 <!-- claim: R1_t21_halfunits_2000C_160kJ -->
  half-units from the rule, for no cause the page names.
- The half-sides of the box around the joint 95 % ellipse reproduce Rawlings and Ekerdt's printed limits within their precision.

## Numerical error

The plug-flow finite-volume model (backward Euler in the residence time) converges at order one: the smallest observed
order on the three finest pairs of the outlet value is 0.996 <!-- claim: fv_order_t300_min -->. pymrm adds no result beyond the
closed form on this page.

## Corrections

- 2026-12-23: the page stated "What the page adds to the books is the parameterisation". Rawlings and Ekerdt (pp. 518-519) already refer the rate constant to a mean temperature for the Arrhenius law, and Froment, De Wilde and Bischoff (2011, p. 436) describe the step for a propane-cracking fit; the page recomputes Rawlings and Ekerdt's example and applies the step to Levenspiel's Problems 2.11 and 2.13 and to Example 3.1.
- 2026-12-23: the reuse advice stated "`closed_form.r2` gives the n-th order fit". `r2` is written for Example 3.1 (charge 10 mol/L, times to 300 s, integer readings, an order between 1 and 2) and fails or misleads on another table; the pieces `fit_power`, `nls_stats`, `minimax_c0fixed` and `arrhenius` work on other tables.
- 2026-12-23: the page stated "this page is the empirical baseline they are compared against" of `C1.1` to `C1.3`. No page compares them with this baseline; `C1.3` compares its law with Boreskov's power law.
- 2026-12-23: the page stated that "`C2.1` and `C2.8` fit Arrhenius lines to their own published estimates". `C2.1` does not; `C2.8` compares printed Arrhenius lines with the tabulated rate-constant estimates.
- 2026-12-23: the page stated "Rawlings and Ekerdt centre at $T_m$ = 400 K, the mean temperature". They also name the mean of the inverse temperature (p. 519) and use it in Section 9.2.6 (p. 531).
- 2026-12-23: the page stated "The order itself is determined to". That holds if the rate is a power law; Levenspiel's Eq. 59 with two constants leaves a sum of squares of 0.093 <!-- claim: R2_eq59_rss_mol_L2 --> against 0.094 <!-- claim: R2_nls_rss --> (mol/L)^2 for the power law.
- 2026-12-23: the page stated "a baseline power-law + Arrhenius fit estimates the slopes (order, activation energy)". The order and the activation energy come from separate fits; no table varies both concentration and temperature, so they are never fitted together.
- 2026-12-23: the page advised to "give the rate at the centre of the data (the concentration or temperature where the correlation vanishes), the slope, and the correlation of the conventional prefactor with its slope". The standard errors, the reference value and the degrees of freedom are needed as well.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `closed_form.py` (closed forms and fits), `model.py`
(finite-volume plug flow), `test_model.py`, `data/` (printed tables, independent check values, each with a provenance
sidecar), `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
