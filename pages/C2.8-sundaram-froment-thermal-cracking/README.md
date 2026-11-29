# C2.8 Sundaram and Froment (1977): steam cracking kinetics from single feeds to mixtures

K. M. Sundaram and G. F. Froment, Modeling of thermal cracking kinetics, I. Thermal
cracking of ethane, propane and their mixtures, *Chem. Eng. Sci.* 32, 601-608 (1977),
doi:10.1016/0009-2509(77)80225-X; II. Cracking of iso-butane, of n-butane and of
mixtures ethane-propane-n-butane, *Chem. Eng. Sci.* 32, 609-617 (1977),
doi:10.1016/0009-2509(77)80226-1.

The papers fit molecular cracking schemes per feed and per temperature, summarise the
estimates by Arrhenius lines, and superpose the single-feed constants into schemes for
mixtures, citing the source of every row. The mixture fits cannot be repeated (their
feeds, volumes and temperature profiles are not printed); the chain of printed constants
can. The page

- compares every printed Arrhenius line with the estimates it summarises:
  21 <!-- claim: R1_n_within_z95_count --> of 22 <!-- claim: R1_n_comparisons --> pairs lie
  within 1.96 <!-- claim: R2_z95_two_sided --> standard errors (k/t);
  6 <!-- claim: R1_n_two_point_pairs --> of them (ethane k2, k5, k6) sit on lines drawn through
  exactly those two estimates, so they test the transcription only. Of the remaining
  16 <!-- claim: R1_n_testable --> testable pairs
  15 <!-- claim: R1_n_within_z95_testable_count --> lie inside, and the 1.96 <!-- claim: R2_z95_two_sided --> band leaves
  0.80 <!-- claim: R1_expected_misses --> misses to chance there; the one outside is ethane
  k8 at 800 C at 2.67 <!-- claim: R1_eth_k8_800_dev_SE -->. Lines through the two printed
  ethane estimates reproduce the printed E of k2, k5 and k6 within
  1.34 <!-- claim: R1_two_point_max_abs_halfunits_k2_k5_k6 --> half-units of the last digit,
  and miss k1 and k8 by 351 <!-- claim: R1_eth_k1_E2pt_halfunits --> and
  3756 <!-- claim: R1_eth_k8_E2pt_halfunits --> half-units: evidence that a 775 C estimate
  entered those two lines, where the text names k1 and k5;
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
  "C3H6 -> 3C2H4", read as 2C3H6 -> 3C2H4; the counts use the main column, and footnotes (a) and (b)
  of Table 6 give row 4 the ethane value "3.85 x 10^11" and row 11 the propane value
  "5.553 x 10^14" in the n-butane mixtures); the adapted frequency factors
  include a factor 12.02 <!-- claim: R3_factor_row12_Bstar --> that the text calls
  "slightly adapted";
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
  the main reaction alone (the run conversions are not printed). Of the "total reaction
  rate" (p. 602) the main reaction carries 0.653 <!-- claim: TC_eth_local_r1_fraction_X0p6 -->
  at the page condition (its share of the ethane consumption rate is
  0.833 <!-- claim: TC_eth_local_ethane_share_r1_X0p6 -->). The sweep over the corners
  integrates with scipy Radau, not pymrm. Taking the mixture's C3H6 = C2H2 + CH4 constant from the ethane fit
  instead would cut propylene in the 50/50 feed from
  10.35 <!-- claim: TC_mix_wt_pct_C3H6_Xp0p75 --> to
  1.70 <!-- claim: TC_mix_row6E_wt_pct_C3H6_Xp0p75 --> wt %.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: table arithmetic, `Scheme` (molecular schemes from printed reaction
  strings), `Feed`, `PlugFlow` (pymrm), `march` (scipy Radau) and the closed forms of
  reaction 1 alone.
- `test_model.py`: fast checks, including one stored claim.
- `data/`: the printed tables (estimates, Arrhenius lines, mixture schemes, equilibrium
  constants, stated numbers), each with a `.meta.yaml` provenance sidecar, and the
  independent check values of the build plan.
