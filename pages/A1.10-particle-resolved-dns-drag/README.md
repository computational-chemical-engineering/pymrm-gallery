# A1.10: Drag from particle-resolved DNS, Beetstra's law against its own data, the next DNS, and a bed

Beetstra, van der Hoef and Kuipers (2007) fitted one drag law (eq. 17) to 35 <!-- claim: r2_cells --> lattice-Boltzmann
simulations of static random sphere arrays but print only the relative deviations of those simulations from three
correlations (Table 2), not the simulated values. This page recovers the simulated values from the table, measures the
fit against them, sets them beside a later DNS of the same kind of arrays printed in the same normalisation (Tang et al.
2015, Table 3, with standard deviations) and Tenneti et al.'s (2011) law, and carries the gap into the force balance of a
homogeneously expanded bed, with Richardson and Zaki as the comparison. pymrm contributes little (`find_roots`); the page
says so.

- **Structures:** `S3` (algebraic closures and one scalar force balance; no operator, grid or solve)
- **References:** R. Beetstra, M. A. van der Hoef and J. A. M. Kuipers, AIChE J. 53(2) 489-501 (2007), doi 10.1002/aic.11065,
  read in full from the page images; Y. Tang, E. A. J. F. Peters, J. A. M. Kuipers, S. H. L. Kriebitzsch and M. A. van der Hoef,
  AIChE J. 61(2) 688-698 (2015), doi 10.1002/aic.14645 (eq. 21, Table 3); S. Tenneti, R. Garg and S. Subramaniam,
  Int. J. Multiphase Flow 37, 1072-1092 (2011) (eq. 43); R. J. Hill, D. L. Koch and A. J. C. Ladd, J. Fluid Mech. 448, 243-278
  (2001) (eqs. 3, 4, 7); Richardson and Zaki (1954) eqs. 33 to 36 from the 1997 reprint, page S94, as A1.5. Not on disk and
  not consulted: van der Hoef et al. J. Fluid Mech. 528, 233 (2005) (the origin of eq. 6), Hill et al. J. Fluid Mech. 448, 213,
  and Wen and Yu (1966); each is used only as the 2007 paper describes it. No PDF and no page image is stored in the repository.
- **Data:** the two printed tables transcribed as strings, and independent check values of a second route. No figure is digitised.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Eq. 17 reproduces Beetstra's own simulations to the printed "8%": the largest deviation of the recovered data is
0.080 <!-- claim: r2_max_abs --> and the mean 0.031 <!-- claim: r2_mean_abs --> over the 35 <!-- claim: r2_cells --> cells of
Table 2. That is not the uncertainty a user inherits. Against Tang et al.'s DNS, in the same normalisation, Beetstra's recovered
data agree within three combined standard deviations (the page's choice) at 4 <!-- claim: r3_pairs100_agree --> of the
6 <!-- claim: r3_pairs100_total --> cells near Re = 100 and differ beyond three at 6 <!-- claim: r3_pairs200_disagree --> of 6
<!-- claim: r3_pairs200_total --> cells near Re = 200 and 8 <!-- claim: r3_pairs1000_disagree --> of 8
<!-- claim: r3_pairs1000_total --> near Re = 1000, by a factor of 1.5 <!-- claim: r3_ratio1000_min_eq21 --> to
2.1 <!-- claim: r3_ratio1000_max_eq21 --> at Re = 1049.4. Tenneti's law is below Tang's data beyond three standard deviations at
8 <!-- claim: r3_ten_below_count --> of 9 <!-- claim: r3_ten_total --> cells at Re = 100 with phi up to 0.5 (sigma as for the pairs,
0.025 <!-- claim: r3_sigma_beetstra --> standing for the "average deviation of 2.5%" Tenneti prints for its law, p. 1089 (an average deviation, not an SD); Tang's DeltaF alone gives
9 <!-- claim: r3_ten_below_count_tang_sd --> of 9 <!-- claim: r3_ten_total -->). Through the
expansion balance F Re = (1 - phi) Ar/18 (derived by the page; Beetstra's two beta-n rules are its limits), the gap between eq. 17 and Tang's data becomes a
factor of up to 1.55 <!-- claim: r4_gap_phi06_Re1000 --> in the gas velocity that holds the same bed at phi = 0.6, against at
most 8.7 % <!-- claim: r4_gap_frac_le100 --> at Re up to 100. Richardson-Zaki cannot arbitrate: its position relative to
the two DNS velocities is the same under three single-sphere laws at 21 <!-- claim: r4_rz_same_all --> of
66 <!-- claim: r4_rz_total --> cells (18 <!-- claim: r4_rz_same_min_rounded --> to 25 <!-- claim: r4_rz_same_max_rounded --> when one constant
of eqs. 33 to 36 moves by 0.005 <!-- claim: r4_rz_step -->; the rule needs fewer than 33 <!-- claim: r4_rz_threshold -->).**

Every verdict has a rule fixed before the run and a printed margin; a miss would be reported as a miss.

- **What the sources print and do not:** the source's own arithmetic closes within half a unit of its last printed digit at
  7 <!-- claim: r1_items_within_half_unit --> of 7 <!-- claim: r1_items_total --> checked items. No source prints a ratio
  between the two DNS or a bed velocity: those are the page's (derived or CHOSEN, labelled on the page). The data error and the fit
  precision are printed only as averages ("on average 2.5%", "8%" and "3%").
- **Misprints and inconsistencies in the sources:** the Fig. 2 caption (p. 495) gives "alpha = 0.2375 + 1.85/Re" for eq. 7 at phi = 0.5,
  which eqs. 7 and 8 as printed do not give (the constant misses by 0.0086 <!-- claim: r1_fig2_const_miss -->; the printed
  "1.85" against 2.00 <!-- claim: r1_fig2_dF_phi05 -->). Page 493 says "phi = 0.4 - 0.9" for what is the voidage range; Table 2's
  footnote says "phi < 0.2" for Wen-Yu, but the phi = 0.2 column is Wen-Yu too. Table 2's middle row is not eq. 7 on eq. 6:
  31 <!-- claim: r2_middle_outside --> of the 35 cells lie outside rounding, largest gap 0.044 <!-- claim: r2_middle_max_gap -->;
  the page says nothing more about it. The bottom row closes on the top row within rounding at 4 <!-- claim: r2_bottom_re21_within -->
  of the 5 <!-- claim: r2_bottom_re21_total --> Ergun cells at Re = 21 and up to 0.032 <!-- claim: r2_bottom_max_gap --> elsewhere.
  References 11 and 22 carry the wrong journal and volume.
- **Limits of the finding:** (1) Everything concerns static arrays, as the paper states. (2) The cause of the gap between Tang's
  and Beetstra's data is disputed in print (Tang p. 696 and Beetstra p. 495, both quoted on the page); the page names none.
  (3) Both standard deviations are over configurations, not standard errors, and Beetstra's "2.5%" is applied to every cell;
  using them is conservative. (4) One of the 20 pairs turns on the rescaling law: z = 3.22 <!-- claim: r3_z_phi03_Re105_eq21 -->
  under eq. 21 and 2.995 <!-- claim: r3_z_phi03_Re105_eq17 --> under eq. 17, so it is undecided; rounding of the printed entries moves it between
  2.977 <!-- claim: r3_z_edge_lo --> and 3.015 <!-- claim: r3_z_edge_hi -->: the disagree/undecided split is within rounding (z = 3 at a Beetstra SD of
  0.0249 <!-- claim: r3_sd_at_z3 -->, against the 0.025 <!-- claim: r3_sigma_beetstra --> used). The 4 <!-- claim: r3_pairs100_agree --> AGREE cells are robust: their largest z
  over the rounding corners is 2.51 <!-- claim: r3_z_agree_max -->. (5) The
  expansion balance assumes a homogeneous bed of particles at rest on average; Richardson-Zaki's position is a comparison, not an
  explanation, and its index at phi = 0.1 is not decided. (6) Viscous-limit Richardson-Zaki index of eq. 6: 9.42 <!-- claim: r4_n0_phi0.1 -->
  at phi = 0.1, 5.83 <!-- claim: r4_n0_phi0.4 --> at 0.4, 4.97 <!-- claim: r4_n0_phi0.6 --> at 0.6; Tenneti's law is outside its stated
  range beyond Re = 300 and phi = 0.5 and is not drawn there. (7) No discretisation exists on this page, so there is no ladder.

## Files

`index.py` (paired `index.ipynb`) is the page; `closed_form.py` the printed laws, conversions and closed-form limits;
`studies.py` the data recovery, the pair verdicts and the bed roots (the claims and the break rows both call
`studies.compute`); `data/` the two transcribed tables and the check values, each with a provenance sidecar.
