# C2.9 Broderick and Gates (1981): DBT hydrodesulfurisation, does the selectivity follow from the paper's own rates?

Broderick, D. H. and Gates, B. C. (1981), *AIChE J.* 27(4), 663-673,
doi:10.1002/aic.690270419.

The paper measures the rates of dibenzothiophene hydrogenolysis and hydrogenation over sulfided
CoO-MoO3/gamma-Al2O3 at three temperatures, prints every rate with its bound (Tables 2-4), fits
ten rate equations (Tables 5-6, with the minimum sum of squares) and concludes that the
selectivity S = r_HYD/r_HDS is strongly affected by temperature and H2S and "approaches a
constant maximum value" at high H2S (p. 670). This page rebuilds the chain from the printed
data to the conclusion, without digitising anything:

- the regression is intact: over all fits, once Table 4 rows 9 and 10 are read as below and
  eq 10's "1 x" is read "1 +", the printed constants give the printed phi_min to a
  largest relative departure of 0.0253 <!-- claim: R1_max_abs_ratio_minus_1_all30 -->, inside
  the rounding band of the printed data, once the C_DBT of Table 4 rows 9 and 10 is read with
  one more leading zero (as printed, eq 3 at 598 K gives 13.4 <!-- claim: R1_break_asprinted_eq3_598 --> times
  phi_min);
- the printed parameter bounds ("95% confidence limits") are not linearised intervals of an
  identifiable kind
  (0.039 <!-- claim: R1_printed_over_marg_min --> to
  1.18 <!-- claim: R1_printed_over_marg_max --> times the marginal ones); the page prints its
  own;
- the temperature effect is carried by the models: S(548)/S(598) is
  2.737 <!-- claim: R4_Smeas_548_over_598 --> measured against
  2.665 <!-- claim: R4_S37_548_over_598 --> from eqs 3/7;
- the H2S effect is overstated by the recommended eqs 3 and 7: at the highest H2S they give
  3.21 <!-- claim: R3_S37_over_Smeas_top_548 -->,
  3.06 <!-- claim: R3_S37_over_Smeas_top_573 --> and
  2.56 <!-- claim: R3_S37_over_Smeas_top_598 --> times the measured S, outside the band of the printed rate bounds at
  35 <!-- claim: R3_count_outside_band_S37_of50 --> of 50 <!-- claim: R3_n_rows --> rows
  (13 <!-- claim: R3_count_outside_10pct_S37 --> of 50 against the paper's own reproducibility per rate);
- S still rises between the two highest-H2S rows (local log slope
  0.416 <!-- claim: R3_local_logslope_meas_573 --> at 573 K, standard deviation
  0.052 <!-- claim: R3_local_logslope_sigma_573 --> from the printed rate bounds,
  0.199 <!-- claim: R3_local_logslope_sigma10_573 --> from the paper's reproducibility per rate): the data up
  to the highest H2S printed do not show the approach to a constant maximum, nor exclude one
  beyond the data, and no printed pair of forms can have one;
- the differential method (plug flow to the paper's "normally <=14%" conversion, the pymrm part) biases S at the
  low-H2S rows by up to 0.250 <!-- claim: R5_low_S_bias_max --> and leaves a misfit factor of
  2.58 <!-- claim: R5_top_S37_over_Sinlet_min --> (the smallest over tables and cases) at the
  highest H2S;
- Figure 10 is drawn at an H2 concentration the data never reach and extends beyond them in
  temperature and H2S; its corner lies outside the data in every coordinate; its label "63.4" needs C_DBT =
  0.00184 <!-- claim: R6_fig10_cd_for_63p4 -->, and the Summary's printed digits alone allow
  28.1 <!-- claim: R6_fig10_corner_round_min --> to
  108.7 <!-- claim: R6_fig10_corner_round_max --> at its corner.

The page does not decide which hydrogenolysis form or adsorption mechanism is right.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: the ten rate forms, the refit and its intervals, the Summary forms with their
  apparent activation energies, and `PlugFlowCheck` (the plug-flow march with pymrm).
- `test_model.py`: fast checks, including two check values and one stored claim.
- `data/`: Tables 2-4, Tables 5-6, the printed numbers and the check values of a second
  route, each with a `.meta.yaml` provenance sidecar.
