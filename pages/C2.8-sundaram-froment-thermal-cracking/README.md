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
  within 1.96 <!-- claim: R2_z95_two_sided --> standard errors (k/t), the miss being ethane
  k8 at 800 C at 2.67 <!-- claim: R1_eth_k8_800_dev_SE -->; lines through the two printed
  ethane estimates reproduce the printed E of k2, k5 and k6 within
  1.34 <!-- claim: R1_two_point_max_abs_halfunits_k2_k5_k6 --> half-units of the last digit,
  and miss k1 and k8 by 351 <!-- claim: R1_eth_k1_E2pt_halfunits --> and
  3756 <!-- claim: R1_eth_k8_E2pt_halfunits --> half-units: evidence that a 775 C estimate
  entered those two lines, where the text names k1 and k5;
- recomputes the stated statistics: apparent activation energy
  50.928 <!-- claim: R2_pro_Eapp_T5weights_kcal --> kcal/mol (printed "50.93"), F =
  3.564 <!-- claim: R2_ibu_F --> against a critical value for 102 and 103 degrees of
  freedom of 1.386 <!-- claim: R2_ibu_Fcrit95_102_103 -->
  (printed "1.35"), and propane model I with 4 <!-- claim: R2_pro_m1_n_t_beyond_z_count -->
  of its five t values beyond the band its text calls "All ... highly significant";
- checks the superposition row by row: 9 <!-- claim: R3_partI_T7_identical --> of
  10 <!-- claim: R3_partI_T7_rows --> rows of part I Table 7 and
  17 <!-- claim: R3_partII_T6_identical --> of 23 <!-- claim: R3_partII_T6_rows --> rows of
  part II Table 6 are identical to their cited source; the adapted frequency factors
  include a factor 12.02 <!-- claim: R3_factor_row12_Bstar --> that the text calls
  "slightly adapted";
- shows where two single-feed fits of one reaction disagree: C3H6 = C2H2 + CH4 has rate
  constants 97.4 <!-- claim: R3_C3H6_C2H2_ethane_over_propane_k_800 --> times apart at
  800 C between the ethane and propane fits;
- integrates ethane model III and the part I Table 7 scheme in an isothermal plug flow in
  the equivalent reactor volume with pymrm (`PlugFlow` in `model.py`) at a page
  condition: the cumulative share of the main ethane reaction is
  0.929 <!-- claim: TC_eth_share_r1_X0p6 --> there and at least
  0.922 <!-- claim: R4_corners_S1_end_min --> over the stated range, against the paper's
  "more than 90%"; taking the mixture's C3H6 = C2H2 + CH4 constant from the ethane fit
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
