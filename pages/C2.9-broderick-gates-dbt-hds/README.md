# C2.9 Broderick and Gates (1981): DBT hydrodesulfurisation, does the selectivity follow from the paper's own rates?

Broderick, D. H. and Gates, B. C. (1981), *AIChE J.* 27(4), 663-673,
doi:10.1002/aic.690270419.

The paper measures the rates of dibenzothiophene hydrogenolysis and hydrogenation over sulfided
CoO-MoO3/gamma-Al2O3 at three temperatures, prints every rate with its bound (Tables 2-4), fits
ten rate equations (Tables 5-6, with the minimum sum of squares) and concludes that the
selectivity S = r_HYD/r_HDS is strongly affected by temperature and H2S and "approaches a
constant maximum value" at high H2S (p. 670). This page rebuilds the chain from the printed
data to the conclusion, without digitising anything:

- the regression is intact: over all fits, once the C_DBT of Table 4 rows 9 and 10 is read with
  one more leading zero and eq 10's "1 x" is read "1 +", the printed constants give the printed
  phi_min to a largest relative departure of 0.0253 <!-- claim: R1_max_abs_ratio_minus_1_all30 -->,
  inside the 99.9 % rounding band of the printed data (largest distance 2.32 <!-- claim: R1_band_z_max --> band standard deviations; as printed, eq 3 at 598 K gives 13.4 <!-- claim: R1_break_asprinted_eq3_598 --> times
  phi_min);
- the printed parameter bounds ("95% confidence limits") are neither the marginal nor the conditional
  linearised intervals recomputed here
  (0.039 <!-- claim: R1_printed_over_marg_min --> to
  1.18 <!-- claim: R1_printed_over_marg_max --> times the marginal ones); the page prints its
  own;
- the temperature effect is carried by eqs 3/7: S(548)/S(598) is
  2.737 <!-- claim: R4_Smeas_548_over_598 --> measured against
  2.665 <!-- claim: R4_S37_548_over_598 --> from eqs 3/7 and
  2.580 <!-- claim: R4_Ssummary_548_over_598 --> from the Summary (2.29 <!-- claim: R4_Ssummary_ratio_gap_sigmas --> standard deviations below the measured ratio);
- the H2S effect is overstated by the recommended eqs 3 and 7: at the highest H2S they give
  3.21 <!-- claim: R3_S37_over_Smeas_top_548 -->,
  3.06 <!-- claim: R3_S37_over_Smeas_top_573 --> and
  2.56 <!-- claim: R3_S37_over_Smeas_top_598 --> times the measured S, outside the band of the printed rate bounds at
  35 <!-- claim: R3_count_outside_band_S37_of50 --> of 50 <!-- claim: R3_n_rows --> rows
  (13 <!-- claim: R3_count_outside_10pct_S37 --> of 50 against the paper's own reproducibility per rate);
- S still rises between the two highest-H2S rows (local log slope
  0.416 <!-- claim: R3_local_logslope_meas_573 --> at 573 K, standard deviation
  0.052 <!-- claim: R3_local_logslope_sigma_573 --> from the printed rate bounds,
  0.199 <!-- claim: R3_local_logslope_sigma10_573 --> from the paper's reproducibility per rate): on the printed rate bounds the slope between the two highest-H2S rows is 6.5 <!-- claim: R3_logslope_meas_sigmas_from_0_598 --> to 9.9 <!-- claim: R3_logslope_meas_sigmas_from_0_548 --> standard deviations above 0 (a constant maximum); on the paper's reproducibility per rate it is 2.8 <!-- claim: R3_logslope_meas_sigmas10_from_0_548 --> to 1.8 <!-- claim: R3_logslope_meas_sigmas10_from_0_598 --> at 598 K, where a flat S lies inside the 95 % band; the data do not exclude a maximum beyond them, and no printed pair of forms can have one;
- the differential method (plug flow to the paper's "normally <=14%" conversion, the pymrm part) biases S at the
  low-H2S rows by up to 0.250 <!-- claim: R5_low_S_bias_max --> and leaves a misfit factor of
  2.58 <!-- claim: R5_top_S37_over_Sinlet_min --> (the smallest over tables and cases) at the
  highest H2S;
- Figure 10 is drawn at an H2 concentration the data never reach and extends beyond them in
  temperature and H2S; its corner lies outside the data in every stated coordinate; its label "63.4", read as S at the corner, needs C_DBT =
  0.00184 <!-- claim: R6_fig10_cd_for_63p4 -->, and the Summary's printed digits alone allow
  28.1 <!-- claim: R6_fig10_corner_round_min --> to
  108.7 <!-- claim: R6_fig10_corner_round_max --> at its corner.

The page does not decide which hydrogenolysis form or adsorption mechanism is right.

## Corrections

- 2026-11-29: the page attached the selectivity ratio 1.201 <!-- claim: R4_Ediff_only_548_over_598 --> to the quoted intrinsic gap "by 1.1 x 10^7 J/kg mol". It belongs to the Summary's difference of its two intrinsic energies,
  1.0e7 <!-- claim: T0_summary_dEterm_Ediff_Jkmol --> J/kmol; the quoted value gives a larger ratio.
- 2026-11-29: the page rounded the largest departure from the printed phi_min and the gap of eq 3/7
  from the measured temperature ratio down into a bound. The largest departure is
  2.53 % <!-- claim: R1_max_abs_ratio_minus_1_all30 --> and the gap is
  1.04 <!-- claim: R4_S37_ratio_gap_sigmas --> standard deviations.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: the ten rate forms, the refit and its intervals, the Summary forms with their
  apparent activation energies, and `PlugFlowCheck` (the plug-flow march with pymrm).
- `test_model.py`: fast checks, including two check values and one stored claim.
- `data/`: Tables 2-4, Tables 5-6, the printed numbers and the check values of a second
  route, each with a `.meta.yaml` provenance sidecar.
