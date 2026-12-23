# A1.10: Drag from particle-resolved DNS, Beetstra's law against its own data, the next DNS, and a bed

Beetstra, van der Hoef and Kuipers (2007) fitted one drag law (eq. 17) to lattice-Boltzmann results for static random sphere arrays at 35 <!-- claim: r2_cells --> conditions and tabulated the relative deviations from three correlations in Table 2. They print only those relative deviations,
not the simulated values. This page recovers the drag values from the table, measures the fit against them, sets them beside a later DNS of
the same kind of arrays printed in the same normalisation (Tang et al. 2015, Table 3, with standard deviations) and Tenneti et al.'s (2011) law,
and carries the gap into the force balance of a homogeneously expanded bed, with Richardson and Zaki as the comparison. pymrm contributes little
(`find_roots`); the page says so.

- **Structures:** `S3` (algebraic closures and one scalar force balance; no operator or grid; the only solve is a scalar root per balance (`find_roots`))
- **References:** R. Beetstra, M. A. van der Hoef and J. A. M. Kuipers, AIChE J. 53(2) 489-501 (2007), doi 10.1002/aic.11065,
  read in full from the page images; Y. Tang, E. A. J. F. Peters, J. A. M. Kuipers, S. H. L. Kriebitzsch and M. A. van der Hoef,
  AIChE J. 61(2) 688-698 (2015), doi 10.1002/aic.14645 (eq. 21, Table 3); S. Tenneti, R. Garg and S. Subramaniam,
  Int. J. Multiphase Flow 37, 1072-1092 (2011) (eq. 43); R. J. Hill, D. L. Koch and A. J. C. Ladd, J. Fluid Mech. 448, 243-278
  (2001) (eqs. 3, 4, 7); R. J. Hill, D. L. Koch and A. J. C. Ladd, J. Fluid Mech. 448, 213-241 (2001), doi 10.1017/S0022112001005948 (eqs. 10, 11, p. 222); D. L. Koch and A. S. Sangani, J. Fluid Mech. 400, 229-263 (1999), doi 10.1017/S0022112099006485 (eq. 25, p. 238; eq. 26 and Table 3, p. 239);
  the erratum to Beetstra et al., AIChE J. 53(11) 3020 (2007), doi 10.1002/aic.11300; Richardson and Zaki (1954) eqs. 33 to 36 from the 1997 reprint, page S94, as A1.5. Not on disk and
  not consulted: van der Hoef et al. J. Fluid Mech. 528, 233 (2005) (the origin of eq. 6), and Wen and Yu (1966); each is used only as the 2007 paper describes it. No PDF and no page image is stored in the repository.
- **Data:** the two printed tables transcribed as strings, and independent check values of a second route. No figure is digitised.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The drag law that Beetstra, van der Hoef and Kuipers (2007) fitted to simulations of flow through static random sphere arrays follows its own
35 <!-- claim: r2_cells --> simulated values to within 8.0 % <!-- claim: r2_max_abs --> (3.1 % <!-- claim: r2_mean_abs --> on average), but that is not its uncertainty: from a particle
Reynolds number Re of about 200 those values lie above the later simulations of Tang et al. (2015) at all 14 <!-- claim: r3_pairs_above200_disagree --> matched conditions, by a factor of
1.5 <!-- claim: r3_ratio1000_min_eq21 --> to 2.1 <!-- claim: r3_ratio1000_max_eq21 --> at Re = 1049.4 (Tang et al. report the disagreement, pages 695 and 696), while near Re = 100 the two agree at
4 <!-- claim: r3_pairs100_agree --> of 6 <!-- claim: r3_pairs100_total -->. At Re = 200 and solids fractions phi up to 0.5 the third law, of Tenneti et al. (2011), is 0.77 <!-- claim: r3_ten_over_tang200_min --> to 1.05 <!-- claim: r3_ten_over_tang200_max --> times Tang's data
and Beetstra's is 1.12 <!-- claim: r3_eq17_over_tang200_min --> to 1.41 <!-- claim: r3_eq17_over_tang200_max --> times them, so the two later simulations stand closer together there, except at phi = 0.2; at Re = 100 Tenneti's law lies below both, at
0.78 <!-- claim: r3_ten_over_tang_min --> to 0.92 <!-- claim: r3_ten_over_tang_max --> times Tang's data. In a homogeneously expanded bed of given particles, using Beetstra's law in place of Tang's data changes the gas velocity by a factor of up to
1.55 <!-- claim: r4_gap_phi06_Re1000 --> (phi = 0.6, Re = 1000), but by 8.7 % <!-- claim: r4_gap_frac_le100 --> or less at Re up to 100. Richardson and Zaki's expansion law gives a higher bed velocity than both at all
22 <!-- claim: r4_rz_slow_above_table1 --> conditions with Re up to 100, by a factor of 1.16 <!-- claim: r4_rz_slow_factor_min --> to 1.40 <!-- claim: r4_rz_slow_factor_max --> with Schiller and Nauman's or Turton and Levenspiel's drag of a single sphere, and by much less in dense arrays with White's or Dallavalle's; from Re = 200 on
it lies above, between or below them, depending on phi and on the single-sphere law.**

- **Uncertainty scale:** "agree" means |ln ratio| within three times hypot(0.025, DeltaF/F_d). 0.025 <!-- claim: r3_sigma_beetstra --> is Beetstra's "on average 2.5%" data error (p. 494) and also stands for the
  "average deviation of 2.5%" Tenneti prints for its law (p. 1089), an average and not an SD. Near Re = 200, 6 <!-- claim: r3_pairs200_disagree --> of 6 <!-- claim: r3_pairs200_total --> matched cells disagree, and near 1000, 8 <!-- claim: r3_pairs1000_disagree --> of 8 <!-- claim: r3_pairs1000_total -->.
  Tenneti's law is below Tang's data by more than that at 8 <!-- claim: r3_ten_below_count --> of 9 <!-- claim: r3_ten_total --> cells at Re = 100 (9 <!-- claim: r3_ten_below_count_tang_sd --> with Tang's SD alone); at Re = 200 it is within it at
  4 <!-- claim: r3_ten_tang200_within --> of 9 <!-- claim: r3_tang200_total --> cells and eq. 17 at 0 <!-- claim: r3_eq17_tang200_within -->.
- **Bed balance:** F Re = (1 - phi) Ar/18, derived by the page; it recovers Beetstra's two beta-n rules for a Wen-Yu-type law in the two limits.
- **Richardson and Zaki, all 66 <!-- claim: r4_rz_total --> cells:** the position relative to the two bed velocities is the same under Schiller-Nauman, White and Turton-Levenspiel at 37 <!-- claim: r4_rz_same_rule --> cells
  (34 <!-- claim: r4_rz_same_rule_lo --> to 38 <!-- claim: r4_rz_same_rule_hi --> when one constant of eqs. 33 to 36 moves by 0.005 <!-- claim: r4_rz_step -->), so by the page's rule (undecided when fewer than 33 <!-- claim: r4_rz_threshold -->) the comparison is decided. The count depends on the laws:
  62 <!-- claim: r4_rz_same_SN_TL --> with Schiller-Nauman and Turton-Levenspiel only, 33 <!-- claim: r4_rz_same_table1 --> (30 <!-- claim: r4_rz_same_table1_lo --> to 35 <!-- claim: r4_rz_same_table1_hi -->) with Dallavalle added to the three. The statement for Re up to 100 holds for all four;
  moving a constant keeps 22 <!-- claim: r4_rz_slow_above_SN_TL_lo --> of the 22 <!-- claim: r4_rz_slow_total --> cells with the first two and 21 <!-- claim: r4_rz_slow_above_table1_lo --> with all four. Eq. 17 at phi = 0 is not used as a single-sphere law: at Re = 1000 its drag is
  1.62 <!-- claim: r4_single_eq17phi0_over_TL --> times Turton and Levenspiel's.
- **Which law to use (static arrays, phi 0.1 to 0.6):** at Re from 200 to 1000 Tang's eq. 21, which follows their data to 4.0 % <!-- claim: r3_eq21_mean_dev --> on average; at Re = 200 and 300 and phi up to 0.5 Tenneti's law is 0.81 <!-- claim: r3_ten_over_eq21_min --> to
  1.02 <!-- claim: r3_ten_over_eq21_max --> times it. At Re from 50 to 100 eq. 17 is 0.95 <!-- claim: r3_eq17_over_eq21_low_min --> to 1.15 <!-- claim: r3_eq17_over_eq21_low_max --> times eq. 21, so either can be used. Do not use eq. 21 above Re = 1000.

Verdict rules are fixed before the run, with one exception: the single-sphere laws compared in the Richardson and Zaki rule were chosen with the counts known, and R4 gives the outcome for the other choices. The page reports the verdicts and prints threshold distances for the underlying comparisons; a miss would be reported as a miss.

- **What the sources print and do not:** the source's own arithmetic closes within half a unit of its last printed digit at
  7 <!-- claim: r1_items_within_half_unit --> of 7 <!-- claim: r1_items_total --> checked items. The disagreement between the DNS is in both later papers (Tang p. 695 and 696, Tenneti p. 1085); the recovered data points, the factor at each matched cell with its verdict, and the bed velocity are the page's (derived or CHOSEN, labelled on the page). The paper prints an average data error of "2.5%" and a maximum and mean fit deviation of "8%" and "3%" for eq. 17.
- **Misprints and inconsistencies in the sources:** the Fig. 2 caption (p. 495) gives "alpha = 0.2375 + 1.85/Re" for eq. 7 at phi = 0.5,
  which eqs. 7 and 8 as printed do not give (the constant misses by 0.0086 <!-- claim: r1_fig2_const_miss -->; the printed
  "1.85" against 2.00 <!-- claim: r1_fig2_dF_phi05 -->). Page 493 says "phi = 0.4 - 0.9" for what is the voidage range; Table 2's
  footnote gives phi < 0.2 for Wen-Yu and phi > 0.2 for Ergun, leaving phi = 0.2 unassigned; the phi = 0.2 entries favour the Wen-Yu interpretation in the page's comparison. The bottom row closes on the top row within rounding at 4 <!-- claim: r2_bottom_re21_within -->
  of the 5 <!-- claim: r2_bottom_re21_total --> Ergun cells at Re = 21 and up to 0.032 <!-- claim: r2_bottom_max_gap --> elsewhere.
  Reference 11 gives the wrong journal for Wen and Yu, and reference 22 gives the wrong volume and page for Richardson and Zaki.
- **Table 2's middle row confirms the recovered values.** On eq. 6 as the Stokes-flow drag it does not reproduce (31 <!-- claim: r2_middle_outside --> of the 35 <!-- claim: r2_cells --> cells outside rounding, largest gap 0.044 <!-- claim: r2_middle_max_gap -->). Solved for that drag instead,
  one value per packing fraction fits 35 <!-- claim: r2_middle_one_stokes_cells --> of the 35 <!-- claim: r2_cells --> entries within rounding (at every packing fraction one entry sets the value and the others are checks), so the row is consistent with eqs. 7 and 8. From phi = 0.4 the value is Carman's as Hill, Koch and Ladd (2001a, p. 222, eq. 11) print it, times 1 - phi, at 23 <!-- claim: r2_middle_carman_within --> of
  23 <!-- claim: r2_middle_carman_total --> entries; at phi = 0.1, 0.2 and 0.3 it is 2.54 <!-- claim: r2_middle_stokes_phi0.1 -->, 4.18 <!-- claim: r2_middle_stokes_phi0.2 --> and 6.61 <!-- claim: r2_middle_stokes_phi0.3 -->. Neither the paper nor the two Hill papers print that Stokes-flow fit. Koch and Sangani (1999, p. 239, eq. 26) print one for phi < 0.4 with `17.14 phi` in its numerator.
  Times 1 - phi and with `16.14` in its place it fits 12 <!-- claim: r2_ks_1614_within --> of the 12 <!-- claim: r2_ks_total --> entries below phi = 0.4 within rounding; with the printed `17.14` it fits 0 <!-- claim: r2_ks_printed_within -->. The entries allow a coefficient from 16.13 <!-- claim: r2_ks_coef_lo --> to 16.19 <!-- claim: r2_ks_coef_hi -->.
  The printed coefficient does give the 5 <!-- claim: r2_ks_table3_within --> values that Koch and Sangani tabulate for eq. 26 (Table 3), so `17.14` is no misprint; where the lower one comes from is not known here.
- **Limits of the finding:** (1) Everything concerns static arrays, as the paper states. (2) Tang et al. (p. 696) and Tenneti et al. (pp. 1074, 1085) attribute under-resolution to the Beetstra simulations and Beetstra et al. report their own resolution test (p. 495), all quoted on the page; the page leaves the cause of the gap open.
  (3) Tang's standard deviations describe scatter over configurations, and the page applies Beetstra's "on average 2.5%" error as a fractional uncertainty proxy at each matched cell. (4) One <!-- claim: r3_pairs_all_undecided --> of the 20 <!-- claim: r3_pairs_all_total --> pairs turns on the rescaling law: z = 3.22 <!-- claim: r3_z_phi03_Re105_eq21 -->
  under eq. 21 and 2.995 <!-- claim: r3_z_phi03_Re105_eq17 --> under eq. 17, so it is undecided; under eq. 17, rounding of the printed entries gives z from
  2.976 <!-- claim: r3_z_edge_lo --> to 3.015 <!-- claim: r3_z_edge_hi -->, crossing the disagree/undecided cutoff. With the printed entries unchanged, z = 3 at an assumed Beetstra fractional uncertainty of
  0.0249 <!-- claim: r3_sd_at_z3 -->, compared with the 0.025 <!-- claim: r3_sigma_beetstra --> used. Near Re = 200 the smallest z is 3.16 <!-- claim: r3_z_min_pairs200 --> (phi = 0.2, eq. 17 rescaling); it falls to 3 at an assumed Beetstra fractional uncertainty of 0.0269 <!-- claim: r3_sd_spread_flip -->, above which that cell no longer disagrees and the SPREAD rule does not hold. Tang's entry at that cell is 8.7 % <!-- claim: r3_tang_phi02_Re200_excess --> above their own eq. 21 while both neighbours are lower than it; with eq. 21 in its place z would be 5.94 <!-- claim: r3_z_phi02_Re200_smooth -->. The 4 <!-- claim: r3_pairs100_agree --> AGREE cells are robust: their largest z
  over the rounding corners is 2.51 <!-- claim: r3_z_agree_max -->. (5) The
  expansion balance assumes a homogeneous bed of particles at rest on average; Richardson-Zaki's position is a comparison, not an
  explanation, and the Richardson-Zaki comparison uses a terminal Reynolds number from each single-sphere law and compares the resulting bed velocities. (6) Viscous-limit Richardson-Zaki index of eq. 6: 9.42 <!-- claim: r4_n0_phi0.1 -->
  at phi = 0.1, 5.83 <!-- claim: r4_n0_phi0.4 --> at 0.4, 4.97 <!-- claim: r4_n0_phi0.6 --> at 0.6; Tenneti's abstract (p. 1072) states its range
  as phi = 0.1 to 0.5 and Re up to 300; the plot is not drawn beyond Re = 300 or phi = 0.5 and does include phi below 0.1. (7) No discretisation exists on this page, so there is no ladder. (8) Beetstra et al. evaluated alpha with "the raw simulation data" for F(phi, 0) "and not expression (6)" (p. 495), while eq. 17 adds that alpha to eq. 6. Table 2's caption and p. 498 do not say which its F^sim contains; the page cannot size the difference. (9) The erratum (AIChE J. 53, 3020, 2007, doi 10.1002/aic.11300) corrects the polydisperse force partition only; the page uses the monodisperse results, which it leaves unchanged.

## Files

`index.py` (paired `index.ipynb`) is the page; `closed_form.py` the printed laws, conversions and closed-form limits;
`studies.py` the data recovery, the pair verdicts and the bed roots (`studies.compute` supplies the metrics read by the claims and is rerun with a keyword override for each break row); `data/` the two transcribed tables and the check values, each with a provenance sidecar.

## Corrections

- 2026-12-22: said that the comparison with Richardson and Zaki "is undecided by the page's rule", with the position "the same under three single-sphere laws at 21" of "66" cells. One of the three laws was eq. 17 at phi = 0, which gives 1.62 <!-- claim: r4_single_eq17phi0_over_TL --> times Turton and Levenspiel's drag of one sphere at Re = 1000, a fit to arrays. With their correlation in its place the position is the same at 37 <!-- claim: r4_rz_same_rule --> cells, so the rule no longer gives undecided, and Richardson and Zaki give a higher bed velocity than both DNS at all 22 <!-- claim: r4_rz_slow_above_table1 --> cells with Re up to 100.
- 2026-12-22: listed Table 2's middle row under misprints and inconsistencies in the sources, and the page said "the middle row is not reproduced either". The row is consistent: with eqs. 7 and 8 it implies one Stokes-flow drag per packing fraction at 35 <!-- claim: r2_middle_one_stokes_cells --> of 35 <!-- claim: r2_cells --> cells. Only its Stokes-flow fit is not printed in the paper.
- 2026-12-22: said "What the page does add to the sources is the comparison itself". Both later papers report the disagreement (Tang et al., pages 695 and 696; Tenneti et al., page 1085); the page adds the recovered data points, the factor and verdict at each matched cell, and the bed velocity.
