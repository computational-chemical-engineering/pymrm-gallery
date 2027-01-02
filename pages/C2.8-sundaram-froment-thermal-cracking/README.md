# C2.8 Sundaram and Froment (1977): steam cracking kinetics from single feeds to mixtures

K. M. Sundaram and G. F. Froment, Modeling of thermal cracking kinetics, I. Thermal
cracking of ethane, propane and their mixtures, *Chem. Eng. Sci.* 32, 601-608 (1977),
doi:10.1016/0009-2509(77)80225-X; II. Cracking of iso-butane, of n-butane and of
mixtures ethane-propane-n-butane, *Chem. Eng. Sci.* 32, 609-617 (1977),
doi:10.1016/0009-2509(77)80226-1.

**The steam-cracking schemes that Sundaram and Froment (1977) print for mixtures follow from their
single-feed fits, apart from a few adapted frequency factors.** For propylene to acetylene and
methane the ethane fit gives 97 <!-- claim: R3_C3H6_C2H2_ethane_over_propane_k_800 --> times the
constant of the propane fit at 800 °C. In the mixtures the yields rule out the ethane constant: it gives a fifth of
the propylene measured in a 50/50 feed at three quarters propane conversion. Row 12 in Table 6 of part II is
very probably printed ten times too large: it gives a fifth of the ethylene that the authors
calculated. The page integrates the schemes with pymrm in an isothermal tube.

The page

- compares the printed Arrhenius lines with the estimates that are tabulated (ethane at 800 and
  825 C, propane at 800 C, iso-butane at 775 C; the n-butane estimates are only points in part II
  Fig. 3 and are not tested):
  21 <!-- claim: R1_n_within_z95_count --> of 22 <!-- claim: R1_n_comparisons --> pairs lie
  within 1.96 <!-- claim: R2_z95_two_sided --> standard errors (k/t);
  9 <!-- claim: R1_n_two_point_pairs --> of them sit on lines through only two estimates (ethane
  k2, k5, k6 at 800 and 825 C; iso-butane k8, k12, k15 at 775 C, whose activation energies rest on
  775 and 800 C only, part II p. 611), so they test the transcription only. Of the remaining
  13 <!-- claim: R1_n_testable --> pairs
  12 <!-- claim: R1_n_within_z95_testable_count --> lie inside, and the 1.96 <!-- claim: R2_z95_two_sided --> band leaves
  0.65 <!-- claim: R1_expected_misses --> misses to chance there; the one outside is ethane
  k8 at 800 C at 2.67 <!-- claim: R1_eth_k8_800_dev_SE -->. Lines through the two printed
  ethane estimates reproduce the printed E of k2, k5 and k6 within
  1.34 <!-- claim: R1_two_point_max_abs_halfunits_k2_k5_k6 --> half-units of the last digit,
  and miss k1 and k8 by 351 <!-- claim: R1_eth_k1_E2pt_halfunits --> and
  3756 <!-- claim: R1_eth_k8_E2pt_halfunits --> half-units, so a 775 C estimate entered those two
  lines. Part I Fig. 2 confirms it: the ethane estimates it plots at 775 C are those of k1 and k8.
  Page 603 points the same way: the weights of acetylene, butadiene and propane were set to zero at
  775 C, and k5 belongs to the step that makes acetylene. So "k5" there should very probably read "k8";
- recomputes the stated statistics: apparent activation energy
  50.928 <!-- claim: R2_pro_Eapp_T5weights_kcal --> kcal/mol (printed "50.93"), F =
  3.564 <!-- claim: R2_ibu_F --> against a critical value for 102 <!-- claim: R2_ibu_dof_model_I --> and 103 <!-- claim: R2_ibu_dof_model_II --> degrees of
  freedom of 1.386 <!-- claim: R2_ibu_Fcrit95_102_103 -->
  (printed "1.35"), and propane model I with 4 <!-- claim: R2_pro_m1_n_t_beyond_z_count -->
  of its 5 <!-- claim: R2_pro_m1_n_t --> t values beyond the two-sided band of
  1.96 <!-- claim: R2_z95_two_sided --> and all 5 <!-- claim: R2_pro_m1_n_t_beyond_one_sided_count -->
  beyond the one-sided band of 1.645 <!-- claim: R2_z95_one_sided -->, where the text says "All ...
  highly significant" and, of k3, "less accurately determined than the other parameters" (part I
  p. 605);
- checks the superposition row by row: 9 <!-- claim: R3_partI_T7_identical --> of
  10 <!-- claim: R3_partI_T7_rows --> rows of part I Table 7 and
  17 <!-- claim: R3_partII_T6_identical --> of 23 <!-- claim: R3_partII_T6_rows --> rows of
  part II Table 6 are identical in A and E to their cited source (part I row 4 printed
  "C3H6 -> 3C2H4", read as 2C3H6 -> 3C2H4; the counts use the main column, and footnote (a)
  of Table 6 gives row 4 the ethane value "3.85 x 10^11" for n-butane with ethane, footnote (b)
  gives row 11 the propane value "5.553 x 10^14" for n-butane with propane, and the ternary
  mixture has neither); the adapted frequency
  factors are part I row 7 and part II rows 4, 11, 12, 13 and 19 (row 1 differs in the last digit of E),
  and part II calls those of rows 12, 13 and 19 "slightly adapted";
- finds a probable misprint in a frequency factor: part II Table 6 row 12 (n-C4H10 -> C3H6 + CH4) is printed with
  A = 7.0 x 10^13, 12.02 <!-- claim: R3_factor_row12_Bstar --> times its source. Of the exponents 13
  and 12 only the second, 7.0 x 10^12 (1.20 <!-- claim: R3_factor_row12_used --> times), comes near
  the authors' own calculated points of part II Fig. 5: ethylene
  20.5 <!-- claim: R6_fig5_C2H4_row12_7e12 --> wt % at 61.3 % n-butane conversion against their
  20.0 <!-- claim: R6_fig5_C2H4_authors --> (figure reading), and
  4.0 <!-- claim: R6_fig5_C2H4_row12_printed --> with the printed exponent (isothermal plug flow,
  800 C and 2 atm; 750 to 850 C and 1.5 to 2.3 atm give the same verdict; part II Figs 4 and 6 point the same way at 800 C and 2 atm). The CSV keeps the printed
  value; the page integrates 7.0 x 10^12;
- shows where two single-feed schemes carry different constants for one reaction:
  C3H6 = C2H2 + CH4 has rate constants 97.4 <!-- claim: R3_C3H6_C2H2_ethane_over_propane_k_800 -->
  times apart at 800 C. The ethane value is a regression estimate; the propane value was
  "estimated by trial and error" (part I p. 605), carries no stated uncertainty, and lies
  8.12 <!-- claim: R3_C3H6_pro_below_eth_SE_800 --> standard errors of the ethane estimate
  from it (6.12 <!-- claim: R3_C3H6_pro_below_eth_SE_825 --> at 825 C);
- integrates ethane model III and the part I Table 7 scheme in an isothermal plug flow in
  the equivalent reactor volume with pymrm (`PlugFlow` in `model.py`) at a page
  condition: the cumulative share of the main ethane reaction is
  0.929 <!-- claim: TC_eth_share_r1_X0p6 --> there and at least
  0.922 <!-- claim: R4_corners_S1_end_min --> up to the cap of 0.95 <!-- claim: R4_corners_cap_fraction --> of its equilibrium conversion
  over the stated range, against the paper's "roughly 90% of the total ethane conversion"
  (p. 603). Without that cap the cumulative share falls through 0.90 <!-- claim: R4_share_level --> in
  12 <!-- claim: R4_corners_n_crossings_uncapped --> of the 12 <!-- claim: R4_corners_n_corners -->
  corners, at ethane conversions of 0.633 <!-- claim: R4_corners_X_cross_min --> to
  0.866 <!-- claim: R4_corners_X_cross_max -->, which are past the equilibrium conversion of
  the main reaction alone. Of the "total reaction
  rate" (p. 602) the main reaction carries 0.653 <!-- claim: TC_eth_local_r1_fraction_X0p6 -->
  at the page condition, and more than 90 % only up to an ethane conversion of
  0.27 <!-- claim: R4_X_all_rates_share_level --> (the paper names no conversion; its share of the ethane consumption rate is
  0.833 <!-- claim: TC_eth_local_ethane_share_r1_X0p6 -->). The sweep over the corners
  integrates with scipy Radau, not pymrm.
- holds the two constants of C3H6 = C2H2 + CH4 against the measured propylene of the 50/50
  ethane-propane feed (part I Fig. 4): at propane conversion 0.75 the measured curve lies at
  8.5 <!-- claim: R6_fig4_C3H6_measured_X75p0 --> wt %, the propane value gives
  10.35 <!-- claim: TC_mix_wt_pct_C3H6_Xp0p75 --> and the ethane value
  1.70 <!-- claim: TC_mix_row6E_wt_pct_C3H6_Xp0p75 -->. From half conversion on the measured propylene
  is 3.3 <!-- claim: R6_fig4_measured_over_ethane_min --> to
  5.8 <!-- claim: R6_fig4_measured_over_ethane_max --> times what the ethane value gives, so the data
  rule out the ethane value in these mixtures. They do not fix the constant: propylene is
  10.9 <!-- claim: R6_fig4_C3H6_zero_value_X75p0 --> wt % with the constant at zero and
  7.0 <!-- claim: R6_fig4_C3H6_tenfold_value_X75p0 --> with ten times the propane value.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: table arithmetic, `Scheme` (molecular schemes from printed reaction
  strings), `Feed`, `PlugFlow` (pymrm), `march` (scipy Radau) and the closed forms of
  reaction 1 alone.
- `test_model.py`: fast checks, including one stored claim.
- `data/`: the printed tables (estimates, Arrhenius lines, mixture schemes, equilibrium
  constants, stated numbers) and the readings of five figures, each with a `.meta.yaml` provenance sidecar, and the
  independent check values of the build plan.

## Corrections

- 2026-12-23: only the 6 ethane pairs were said to "sit on lines drawn through
  exactly those two estimates", leaving 16 testable pairs with 15 inside. The iso-butane lines of k8, k12 and k15 also
  rest on two estimates only (part II p. 611): 9 pairs pass by construction, and 12 of the 13 others
  lie inside.
- 2026-12-23: a factor 12.02 on row 12 of part II Table 6 was reported as what the paper calls
  "slightly adapted", with the exponent called undecidable, and the reuse
  advice was to take the constants from the CSV. The authors' calculated points of part II Fig. 5
  decide it: 7.0 x 10^13 is very probably a misprint for 7.0 x 10^12.
- 2026-12-23: "the feeds, equivalent volumes and temperature profiles of the mixture runs are not
  printed" and "The mixture fits themselves cannot be tested". Feed compositions and measured yield
  curves are printed (part I Fig. 4, part II Figs 4 to 6), and in the mixtures they rule out the ethane constant of
  C3H6 = C2H2 + CH4.
- 2026-12-23: "compares every printed Arrhenius line with the estimates it summarises". The n-butane
  lines are not tested, the propane lines at 800 C only and the iso-butane lines at 775 C only.
- 2026-12-23: which of k5 and k8 the authors estimated at 775 C was called undecidable. Part I
  Fig. 2 plots k1 and k8.
- 2026-12-23: "neither supports" the statement that reaction 1 carries more than 90 % of the total
  reaction rate. It holds at the page condition up to an ethane conversion of about 0.27.
- 2026-12-23: the reuse advice presented the ethane fit's constant of C3H6 = C2H2 + CH4 as something
  to consider for an ethane-rich feed. For the feed with 75 wt % ethane of part II Fig. 5 it gives
  1.6 <!-- claim: R6_fig5_C3H6_row2_ethane --> wt % propylene at 61.3 % n-butane conversion, where
  4.8 <!-- claim: R6_fig5_C3H6_measured --> was measured.
- 2027-01-02: "Row 4 with ethane and row 11 with propane take the values of footnotes (a) and (b) of
  Table 6." Table 6 marks footnote (a) only in the column of n-butane with ethane and footnote (b) only in
  the column of n-butane with propane; the column of the ternary mixture has plain crosses in both rows and
  takes the main values.
- 2027-01-02: "The yields rule out the ethane constant: it gives a fifth of the propylene measured in a
  50/50 feed at three quarters propane conversion." The measured yields that rule it out are those of
  two mixtures, ethane with propane (part I Fig. 4) and ethane with n-butane (part II Fig. 5). For ethane
  alone the ethane value is the authors' own fit (part I Table 2 and p. 603), and the page tests nothing
  between 75 wt % and pure ethane.
- 2027-01-02: "Check `element_imbalance()` first: part II Table 6 row 17, 1-C4H8 → C6+, does not balance
  as printed." Rows 17, 22 and 23 do not balance as printed (1-C4H8, 2-C4H8 and C3H4 → C6+).
