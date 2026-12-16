# C1.5: Power-law + Arrhenius, what a baseline empirical fit determines

Levenspiel (1999) fits a power law to a batch table graphically and states that the frequency factor does not affect the
temperature sensitivity; Rawlings and Ekerdt (2025) warn that plus/minus limits on the log prefactor and scaled
activation energy are misleading. This page fits the baseline law to the books' own printed tables and asks what the numbers
determine.

- **Structures:** `S1` (rate law)
- **Reference:** the catalogue gives no citation; the page reads Levenspiel, *Chemical Reaction Engineering*, 3rd ed.,
  Wiley 1999 (Chapters 2 and 3; ISBN 0-471-25424-X), and uses Rawlings and Ekerdt, *Chemical Reactor Analysis and
  Design Fundamentals*, 2nd ed., 5th printing, Nob Hill 2025 (Eq. 5.37, Example 9.1; ISBN 978-0-9759377-2-9) as a
  cross-check only
- **Data:** printed tables transcribed from page images; the Example 3.1 points have no source in the book, and the
  problem tables (Problems 2.11 and 2.13) are never treated as kinetics
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**On the designs tested, a baseline power-law + Arrhenius fit estimates the slopes (order, activation energy) and gives
smaller standard errors for the centred log rate constants than for the conventional log prefactors.**

- Example 3.1 (order from nonlinear least squares, charge exact): 1.456 <!-- claim: R2_nls_n --> with standard error
  0.081 <!-- claim: R2_nls_se_n --> on 4 <!-- claim: R2_nls_dof --> degrees of freedom. The correlation of ln k with
  the order is -0.9837 <!-- claim: R2_nls_rho_lnk_n_molL --> in mol/L and -0.99930 <!-- claim: R2_nls_rho_lnk_n_SI -->
  in SI units. The standard error of ln k is 5.57 <!-- claim: R2_nls_se_ratio_lnk_over_lnkref --> times (26.8 <!-- claim: R2_nls_se_ratio_SI --> in SI) that of ln k_ref at the concentration where the correlation vanishes.
- Rawlings and Ekerdt's design: 0.9867 <!-- claim: R3_re91_rho_lnk0_E -->, ratio 6.16 <!-- claim: R3_re91_se_ratio_lnk0_over_lnkc -->. Problem 2.11: 0.99983 <!-- claim: R3_ants_rho_lnk0_E -->, ratio 54 <!-- claim: R3_ants_se_ratio -->. Problem 2.13: 0.999984 <!-- claim: R3_melon_rho_lnk0_E -->, ratio 177 <!-- claim: R3_melon_se_ratio -->. In these unweighted Arrhenius fits with a common positive error variance, the
  intercept-slope correlation depends only on the abscissae and is invariant to rescaling that variance. The standard-error ratio is 1/sqrt(1-rho^2) <!-- claim: se_ratio_identity_gap --> of the same fit, so each ratio restates its correlation.
- The printed integers of Example 3.1 exclude first order only if the charge is exact: the box test gives 0.571 <!-- claim: R2_n1_minimax_C0exact_mol_L --> mol/L against half a printed unit with it exact, 0.474 <!-- claim: R2_n1_minimax_C0free_mol_L --> with it a rounded reading.
- Table 2.1 is reproduced within one half-unit of its last printed digit in 14 <!-- claim: R1_t21_n_within_1hu_codata_27315 -->
  of 16 <!-- claim: R1_t21_n_cells --> cells; 2000 C / 160 kJ/mol is 2.24 <!-- claim: R1_t21_halfunits_2000C_160kJ -->
  half-units from the rule, for no cause the page names.
- The half-sides of the box around the joint 95 % ellipse reproduce Rawlings and Ekerdt's printed limits within their precision.

## Numerical error

The plug-flow finite-volume model (backward Euler in the residence time) converges at order one: the smallest observed
order on the three finest pairs of the outlet value is 0.996 <!-- claim: fv_order_t300_min -->. pymrm adds no result beyond the
closed form on this page.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `closed_form.py` (closed forms and fits), `model.py`
(finite-volume plug flow), `test_model.py`, `data/` (printed tables, independent check values, each with a provenance
sidecar), `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
