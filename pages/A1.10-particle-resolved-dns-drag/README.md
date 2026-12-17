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
  (2001) (eqs. 3, 4, 7); R. J. Hill, D. L. Koch and A. J. C. Ladd, J. Fluid Mech. 448, 213-241 (2001), doi 10.1017/S0022112001005948 (eqs. 10, 11, p. 222);
  the erratum to Beetstra et al., AIChE J. 53(11) 3020 (2007), doi 10.1002/aic.11300; Richardson and Zaki (1954) eqs. 33 to 36 from the 1997 reprint, page S94, as A1.5. Not on disk and
  not consulted: van der Hoef et al. J. Fluid Mech. 528, 233 (2005) (the origin of eq. 6), and Wen and Yu (1966); each is used only as the 2007 paper describes it. No PDF and no page image is stored in the repository.
- **Data:** the two printed tables transcribed as strings, and independent check values of a second route. No figure is digitised.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Table 2's printed deviations for eq. 17 give a largest absolute deviation of 0.080 <!-- claim: r2_max_abs --> and a mean absolute
deviation of 0.031 <!-- claim: r2_mean_abs --> across 35 <!-- claim: r2_cells --> cells, consistent with the paper's printed "8%" maximum; that fit band is
not the uncertainty a user inherits. Against Tang et al.'s DNS, in the same normalisation, Beetstra's recovered data agree within three times the chosen
log-ratio uncertainty scale at 4 <!-- claim: r3_pairs100_agree --> of the 6 <!-- claim: r3_pairs100_total --> matched cells near Re = 100 and differ
beyond that threshold at 6 <!-- claim: r3_pairs200_disagree --> of 6 <!-- claim: r3_pairs200_total --> matched cells near Re = 200 and 8
<!-- claim: r3_pairs1000_disagree --> of 8 <!-- claim: r3_pairs1000_total --> near Re = 1000, by a factor of 1.5 <!-- claim: r3_ratio1000_min_eq21 -->
to 2.1 <!-- claim: r3_ratio1000_max_eq21 --> at Re = 1049.4, so the gap to Tang's DNS is larger at Re >= 200. Tenneti's law is below Tang's data by more than three
times the chosen log-ratio uncertainty scale at 8 <!-- claim: r3_ten_below_count --> of 9 <!-- claim: r3_ten_total --> cells at Re = 100 with phi up to 0.5. The scale
is hypot(0.025, DeltaF/F_d): 0.025 <!-- claim: r3_sigma_beetstra --> is Beetstra's "on average 2.5%" data error (p. 494) for the pairs and stands for the "average deviation of 2.5%" Tenneti prints for its law (p. 1089), an average and not an SD;
using Tang's fractional SD alone gives 9 <!-- claim: r3_ten_below_count_tang_sd --> of 9 <!-- claim: r3_ten_total -->. At Tang's sampled cells, the expansion balance
F Re = (1 - phi) Ar/18 (derived by the page, and recovering Beetstra's two beta-n rules for a Wen-Yu-type law in the two limits) turns the gap between eq. 17 and Tang's data into a
bed-velocity factor of up to 1.55 <!-- claim: r4_gap_phi06_Re1000 --> at phi = 0.6 and a largest gap of 8.7 % <!-- claim: r4_gap_frac_le100 --> at Re up to 100. The Richardson-Zaki
comparison is undecided by the page's rule: its position relative to the two bed velocities is the same under three single-sphere laws at 21 <!-- claim: r4_rz_same_all --> of
66 <!-- claim: r4_rz_total --> cells (18 <!-- claim: r4_rz_same_min_rounded --> to 25 <!-- claim: r4_rz_same_max_rounded --> when one constant
of eqs. 33 to 36 moves by 0.005 <!-- claim: r4_rz_step -->, with the rule requiring fewer than 33 <!-- claim: r4_rz_threshold -->).**

Verdict rules are fixed before the run. The page reports the verdicts and prints threshold distances for the underlying comparisons; a miss would be reported as a miss.

- **What the sources print and do not:** the source's own arithmetic closes within half a unit of its last printed digit at
  7 <!-- claim: r1_items_within_half_unit --> of 7 <!-- claim: r1_items_total --> checked items. None of the four papers read for this page (Beetstra 2007, Tang 2015, Tenneti 2011, Hill 2001) prints a ratio
  between the two DNS or a bed velocity: those are the page's (derived or CHOSEN, labelled on the page). The paper prints an average data error of "2.5%" and a maximum and mean fit deviation of "8%" and "3%" for eq. 17.
- **Misprints and inconsistencies in the sources:** the Fig. 2 caption (p. 495) gives "alpha = 0.2375 + 1.85/Re" for eq. 7 at phi = 0.5,
  which eqs. 7 and 8 as printed do not give (the constant misses by 0.0086 <!-- claim: r1_fig2_const_miss -->; the printed
  "1.85" against 2.00 <!-- claim: r1_fig2_dF_phi05 -->). Page 493 says "phi = 0.4 - 0.9" for what is the voidage range; Table 2's
  footnote gives phi < 0.2 for Wen-Yu and phi > 0.2 for Ergun, leaving phi = 0.2 unassigned; the phi = 0.2 entries favour the Wen-Yu interpretation in the page's comparison. Table 2's middle row is not eq. 7 on eq. 6:
  31 <!-- claim: r2_middle_outside --> of the 35 cells lie outside rounding, largest gap 0.044 <!-- claim: r2_middle_max_gap -->;
  the Stokes-flow drag of random arrays printed by Hill, Koch and Ladd (2001a, J. Fluid Mech. 448, 213, eqs. 10 and 11, p. 222; their simulated values in table 1 are not compared) does not reproduce it either: with the Stokes term as (1 - phi) times the closer of the two, the row is off by 2.6 <!-- claim: r2_middle_hill_half_phi01 --> half units of its printed digit at phi = 0.1, 98 <!-- claim: r2_middle_hill_half_phi03 --> at phi = 0.3 and 1.2 <!-- claim: r2_middle_hill_half_phi05 --> at phi = 0.5, largest 98 <!-- claim: r2_middle_hill_half_max -->. The bottom row closes on the top row within rounding at 4 <!-- claim: r2_bottom_re21_within -->
  of the 5 <!-- claim: r2_bottom_re21_total --> Ergun cells at Re = 21 and up to 0.032 <!-- claim: r2_bottom_max_gap --> elsewhere.
  Reference 11 gives the wrong journal for Wen and Yu, and reference 22 gives the wrong volume and page for Richardson and Zaki.
- **Limits of the finding:** (1) Everything concerns static arrays, as the paper states. (2) Tang et al. attribute under-resolution to the Beetstra law (p. 696) and Beetstra et al. report their own resolution test (p. 495), both quoted on the page; the page leaves the cause of the gap open.
  (3) Tang's standard deviations describe scatter over configurations, and the page applies Beetstra's "on average 2.5%" error as a fractional uncertainty proxy at each matched cell. (4) One <!-- claim: r3_pairs_all_undecided --> of the 20 <!-- claim: r3_pairs_all_total --> pairs turns on the rescaling law: z = 3.22 <!-- claim: r3_z_phi03_Re105_eq21 -->
  under eq. 21 and 2.995 <!-- claim: r3_z_phi03_Re105_eq17 --> under eq. 17, so it is undecided; under eq. 17, rounding of the printed entries gives z from
  2.976 <!-- claim: r3_z_edge_lo --> to 3.015 <!-- claim: r3_z_edge_hi -->, crossing the disagree/undecided cutoff. With the printed entries unchanged, z = 3 at an assumed Beetstra fractional uncertainty of
  0.0249 <!-- claim: r3_sd_at_z3 -->, compared with the 0.025 <!-- claim: r3_sigma_beetstra --> used. Near Re = 200 the smallest z is 3.16 <!-- claim: r3_z_min_pairs200 --> (phi = 0.2, eq. 17 rescaling); it falls to 3 at an assumed Beetstra fractional uncertainty of 0.0269 <!-- claim: r3_sd_spread_flip -->, above which that cell no longer disagrees and the SPREAD rule does not hold. The 4 <!-- claim: r3_pairs100_agree --> AGREE cells are robust: their largest z
  over the rounding corners is 2.51 <!-- claim: r3_z_agree_max -->. (5) The
  expansion balance assumes a homogeneous bed of particles at rest on average; Richardson-Zaki's position is a comparison, not an
  explanation, and the Richardson-Zaki comparison uses a terminal Reynolds number from each single-sphere law and compares the resulting bed velocities. (6) Viscous-limit Richardson-Zaki index of eq. 6: 9.42 <!-- claim: r4_n0_phi0.1 -->
  at phi = 0.1, 5.83 <!-- claim: r4_n0_phi0.4 --> at 0.4, 4.97 <!-- claim: r4_n0_phi0.6 --> at 0.6; Tenneti's abstract (p. 1072) states its range
  as phi = 0.1 to 0.5 and Re up to 300; the plot is not drawn beyond Re = 300 or phi = 0.5 and does include phi below 0.1. (7) No discretisation exists on this page, so there is no ladder. (8) Beetstra et al. evaluated alpha with "the raw simulation data" for F(phi, 0) "and not expression (6)" (p. 495), while eq. 17 adds that alpha to eq. 6. Table 2's caption and p. 498 do not say which its F^sim contains; the page cannot size the difference. (9) The erratum (AIChE J. 53, 3020, 2007, doi 10.1002/aic.11300) corrects the polydisperse force partition only; the page uses the monodisperse results, which it leaves unchanged.

## Files

`index.py` (paired `index.ipynb`) is the page; `closed_form.py` the printed laws, conversions and closed-form limits;
`studies.py` the data recovery, the pair verdicts and the bed roots (`studies.compute` supplies the metrics read by the claims and is rerun with a keyword override for each break row); `data/` the two transcribed tables and the check values, each with a provenance sidecar.
