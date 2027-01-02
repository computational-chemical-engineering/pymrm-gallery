# C2.9 Broderick and Gates (1981): DBT hydrodesulfurisation, does the selectivity follow from the paper's own rates?

Broderick, D. H. and Gates, B. C. (1981), *AIChE J.* 27(4), 663-673,
doi:10.1002/aic.690270419.

**The rate equations that Broderick and Gates (1981) recommend for dibenzothiophene
(eqs 3 and 7) overstate the selectivity, hydrogenation over hydrogenolysis, at high H2S: at the
highest H2S concentration tested (about 0.07 kmol/m3) they give 2.6 <!-- claim: R3_S37_over_Smeas_top_598 --> (598 K) to 3.2 <!-- claim: R3_S37_over_Smeas_top_548 --> (548 K)
times the measured value.** With the paper's eq 5 for hydrogenolysis the factor is 1.29 <!-- claim: R3_S57_over_Smeas_top_598 --> to
1.45 <!-- claim: R3_S57_over_Smeas_top_548 -->. At the standard feed (0.02 kmol/m3 H2S, 0.032 DBT, 0.19 to 0.20 H2) eqs 3 and 7 follow
the measured temperature effect on the selectivity to within 9 % <!-- claim: R4_S37_step_548_573_below_meas -->
over each step of 25 K; over all feeds near 0.02 kmol/m3 H2S the largest deviation is 15 % <!-- claim: R4_S37_step_gap_max_feeds -->. The selectivity still rises between the two highest H2S
concentrations; the data neither show nor exclude the constant maximum that the paper reads
from its Figure 9. The page rebuilds the fits from the printed rates.

The paper measures the rates of dibenzothiophene hydrogenolysis and hydrogenation over sulfided
CoO-MoO3/gamma-Al2O3 at three temperatures, prints the rates its fits use with their bounds
(Tables 2-4), gives the ten best-fitting rate equations (Tables 5-6, with the minimum sum of
squares) and concludes that the selectivity S = r_HYD/r_HDS is strongly affected by temperature
and H2S and "approaches a constant maximum value" at high H2S (p. 670). The selectivity S = r_HYD/r_HDS is hydrogenation over hydrogenolysis, as in Figs 9 and 10 and on p. 671; p. 664 defines it the other way round, r_HDS/r_HYD. This page rebuilds the
chain from the printed data to the conclusion, without digitising anything:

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
- at the standard feed (C_DBT 0.032, C_H2 0.19 to 0.20, C_H2S 0.02 kmol/m3) eqs 3/7 follow the temperature effect:
  S(548)/S(598) is 2.737 <!-- claim: R4_Smeas_548_over_598 --> measured against
  2.665 <!-- claim: R4_S37_548_over_598 --> from eqs 3/7 and
  2.580 <!-- claim: R4_Ssummary_548_over_598 --> from the Summary
  (2.29 <!-- claim: R4_Ssummary_ratio_gap_sigmas --> standard deviations below the measured ratio);
  over the two steps of 25 K eqs 3/7 are 9 % <!-- claim: R4_S37_step_548_573_below_meas --> below and
  7 % <!-- claim: R4_S37_step_573_598_above_meas --> above the measured ratio;
  at the two highest H2S levels they overstate it
  (2.95 <!-- claim: R3_S37_548_over_598_0p04 --> against
  2.30 <!-- claim: R3_Smeas_548_over_598_0p04 --> near 0.04,
  3.19 <!-- claim: R3_S37_548_over_598_top --> against
  2.54 <!-- claim: R3_Smeas_548_over_598_top --> near 0.07 kmol/m3);
- at the highest H2S the recommended eqs 3 and 7 give
  3.21 <!-- claim: R3_S37_over_Smeas_top_548 -->,
  3.06 <!-- claim: R3_S37_over_Smeas_top_573 --> and
  2.56 <!-- claim: R3_S37_over_Smeas_top_598 --> times the measured S (548, 573, 598 K); over all
  rows they lie outside the band of the printed rate bounds at
  35 <!-- claim: R3_count_outside_band_S37_of50 --> of 50 <!-- claim: R3_n_rows -->
  (13 <!-- claim: R3_count_outside_10pct_S37 --> of 50 against the paper's own reproducibility per rate);
- the size and place of this misfit belong to the constants of Table 5, from an unweighted fit in which the large
  rates count most: refitted with equal relative errors, eq 3 gives
  1.22 <!-- claim: R3_rel_S37_over_Smeas_top_548 -->,
  1.25 <!-- claim: R3_rel_S37_over_Smeas_top_573 --> and
  1.26 <!-- claim: R3_rel_S37_over_Smeas_top_598 --> times S at the highest H2S, but
  2.4 <!-- claim: R3_rel_S37_over_Smeas_low_548 -->,
  2.4 <!-- claim: R3_rel_S37_over_Smeas_low_573 --> and
  1.9 <!-- claim: R3_rel_S37_over_Smeas_low_598 --> times at the lowest;
- S still rises between the two highest-H2S rows (local log slope
  0.416 <!-- claim: R3_local_logslope_meas_573 --> at 573 K, standard deviation
  0.052 <!-- claim: R3_local_logslope_sigma_573 --> from the printed rate bounds,
  0.199 <!-- claim: R3_local_logslope_sigma10_573 --> from the paper's reproducibility per rate).
  The data neither show nor exclude a constant maximum, because curves with and without one both
  fit the H2S series at 573 K (chi-square 1.7 <!-- claim: R3_chi2_max_573 --> and
  0.6 <!-- claim: R3_chi2_nomax_573 -->, 2 degrees of freedom) and 598 K
  (0.03 <!-- claim: R3_chi2_max_598 --> and 1.4 <!-- claim: R3_chi2_nomax_598 -->); at 548 K neither
  does within the printed bounds (29.1 <!-- claim: R3_chi2_max_548 --> and
  27.8 <!-- claim: R3_chi2_nomax_548 -->), but within the paper's +-10 % per rate both do
  (2.58 <!-- claim: R3_chi2_max_10pct_548 --> and 2.49 <!-- claim: R3_chi2_nomax_10pct_548 -->). No printed
  pair of forms can have a maximum;
- the differential method (plug flow to the paper's "normally <=14%" conversion, the pymrm part) biases S at the
  low-H2S rows by up to 0.250 <!-- claim: R5_low_S_bias_max --> if the bed follows eqs 3 and 7
  (0.48 <!-- claim: R5_low_S_bias_max_eq5 --> with eq 5 in place of eq 3) and leaves a misfit factor of
  2.58 <!-- claim: R5_top_S37_over_Sinlet_min --> (the smallest over tables and cases, eqs 3 and 7) at the
  highest H2S;
- Figure 10 is drawn at an H2 concentration the data never reach and extends beyond them in
  temperature and H2S; its corner lies outside the data in every stated coordinate; its label "63.4", read as S at the corner, needs C_DBT =
  0.00184 <!-- claim: R6_fig10_cd_for_63p4 -->, and the Summary's printed digits alone allow S from
  28.1 <!-- claim: R6_fig10_corner_round_min --> to
  108.7 <!-- claim: R6_fig10_corner_round_max --> at its corner (C_DBT 0.032).

The data fit eqs 5 and 6 better than eq 3 with the same number of constants, as the paper notes
for eq 5; which of the two forms, and which adsorption mechanism, is right is not decided here.

## Corrections

- 2027-01-02: "to within 9 %" at 0.02 kmol/m3 H2S stood without its feed. It holds at the
  standard C_DBT and C_H2; at C_DBT 0.008 the deviation over a step is 15 % <!-- claim: R4_S37_step_gap_max_feeds -->.
- 2027-01-02: the finding said that the fits are intact once two concentrations of Table 4 are
  corrected. The three fits of eq 10 also need "1 +" for the printed "1 x".
- 2027-01-02: the Reuse section advised eq 5 with eq 7 without a range, and a comparison with
  Tables 2-4 without saying that the CSV file keeps the two misprinted concentrations of Table 4.
- 2027-01-02: `PlugFlowCheck` with another network returned numbers after the hydrogen had run
  out; it now raises an error. `PlugFlowCheckEq5` ignored `hds=False` and `power3`.
- 2027-01-02: the Reuse section called `C2.1` "parity and refit of a fitted kinetics". Nothing is
  fitted on `C2.1`.
- 2026-11-29: the page attached the selectivity ratio 1.201 <!-- claim: R4_Ediff_only_548_over_598 --> to the quoted intrinsic gap "by 1.1 x 10^7 J/kg mol". It belongs to the Summary's difference of its two intrinsic energies,
  1.0e7 <!-- claim: T0_summary_dEterm_Ediff_Jkmol --> J/kmol; the quoted value gives a larger ratio.
- 2026-11-29: the page rounded the largest departure from the printed phi_min and the gap of eq 3/7
  from the measured temperature ratio down into a bound. The largest departure is
  2.53 % <!-- claim: R1_max_abs_ratio_minus_1_all30 --> and the gap is
  1.04 <!-- claim: R4_S37_ratio_gap_sigmas --> standard deviations.

- 2026-12-23: stated that on the printed rate bounds the data do not show the approach to a
  constant maximum selectivity. The test only showed that no maximum is reached by 0.07 kmol/m3
  H2S; curves with and without a maximum both fit the H2S series at 573 and 598 K, so the data
  neither show nor exclude one.
- 2026-12-23: stated without a condition that eqs 3/7 reproduce the temperature effect on the
  selectivity. That holds at the standard feed (C_DBT 0.032, C_H2 0.19 to 0.20, C_H2S
  0.02 kmol/m3); at the two highest H2S levels they overstate it.
- 2026-12-23: called `PlugFlowCheck` a reusable march for any two-route kinetics. It marches
  eqs 3 and 7 with the DBT stoichiometry only, for a feed with more H2 than the conversion uses.
- 2026-12-23: stated that the paper prints its full rate data set and fits ten rate equations.
  It prints the rates used in the fits and the ten best-fitting equations; the full set of data
  and the list of equations tested are in Broderick's thesis (1980).
- 2026-12-23: stated that these data do not decide which hydrogenolysis form is right. They fit
  eqs 5 and 6 better than eq 3, and the paper says so for eq 5; only the choice between eqs 5
  and 6 stays open.
- 2026-12-23: advised eqs 3 and 7 for design inside the concentration ranges of Tables 2-4, with
  a warning for the selectivity only. At the highest H2S eq 3 gives only
  0.30 <!-- claim: R3_r3_over_rHDS_top_548 --> to
  0.37 <!-- claim: R3_r3_over_rHDS_top_598 --> of the measured hydrogenolysis rate, and the
  tables vary one concentration at a time.
- 2026-12-23: gave 0.250 <!-- claim: R5_low_S_bias_max --> as the largest bias of the differential method at low H2S. That value
  assumes eqs 3 and 7; with eq 5 it is 0.48 <!-- claim: R5_low_S_bias_max_eq5 -->.
- 2026-12-23: called D3.9 a planned page. It is published.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: the ten rate forms, the refit and its intervals, the Summary forms with their
  apparent activation energies, the two curves for the H2S series, and `PlugFlowCheck` (the
  plug-flow march with pymrm; `PlugFlowCheckEq5` with eq 5).
- `test_model.py`: fast checks, including two check values and one stored claim.
- `data/`: Tables 2-4, Tables 5-6, the printed numbers and the check values of a second
  route, each with a `.meta.yaml` provenance sidecar.
