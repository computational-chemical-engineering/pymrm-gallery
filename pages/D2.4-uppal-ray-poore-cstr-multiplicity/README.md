# D2.4: Multiplicity & ignition/extinction, what Uppal, Ray and Poore's criteria decide for the CSTR

A cooled stirred tank with an exothermic first-order reaction can have a cold and a hot steady state at the same feed, or no
stable steady state at all, and then it oscillates. Uppal, Ray and Poore (1974) give formulas that tell, from the heat of
reaction, the cooling, the activation energy and the coolant temperature, which of these a tank can show as its Damkohler number
Da (the rate constant at the feed temperature times the residence time) changes. **The folds, the values of Da at which the cold
or the hot steady state ceases to exist, do not alone give the range of Da in which the tank jumps between cold and hot, because
the hot state can start to oscillate first: in the paper's case 2 (infinite activation energy, coolant at feed temperature) the
oscillating tank falls back to the cold state at Da = 0.082 by the paper's computation, far above the fold of the hot state at
0.048 <!-- claim: r2_c2_Da_hot_fold -->. Use the formulas with the real activation energy, not the paper's chart for an infinite one, when a tank lies near a line
between two kinds of behaviour: at a dimensionless activation energy gamma = 40 the lines have moved, and
four <!-- claim: r7_critical_cases --> of the paper's seven tanks belong to another kind than the chart gives.** Recomputed on the
paper's model, the formulas are right once a slip in each of Eqs 9 and 10 is corrected, and 41 <!-- claim: r4_cells_within_unit --> of the 44 <!-- claim: r4_cells_total --> fold and Hopf-point
entries compared in Table 1 agree to within one unit of the last digit.

- **Structures:** `S1` (two ODEs in time, a lumped CSTR)
- **Reference:** A. Uppal, W. H. Ray and A. B. Poore, *Chem. Eng. Sci.* 29(4), 967-985 (1974), doi 10.1016/0009-2509(74)80089-8, read in full from the page
  images (Eqs 1 to 33, Table 1, the figure captions). Earlier work as the paper gives it: Liljenroth (1918), Van Heerden (1953), Bilous and
  Amundson (1955), Aris and Amundson (1958), and Poore for Eqs 28, 29 and 31 to 33 and the classification. None of these was read. The page says nothing about distributed reactors.
- **Data:** Table 1 and the printed caption and text values, transcribed from the page images as strings; no figure is digitised and
  no PDF or page image is stored
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

- The paper's analytic criteria agree with an independent computation on its model to a relative gap of at most 1e-9 <!-- claim: r1_fold_gap --> at the points tested,
  once two slips in Eqs 9 and 10 are corrected.
- For gamma to infinity a tank with B less than both 4(1 + beta) (Eq 14) and 3 + beta + 2 sqrt(2 + beta) (Eq 28) is in region I: one stable
  steady state at every Da and no limit cycle (p. 974).
- At a test condition of the page (gamma = 20 and x2c = -2 as in the paper's Fig. 2(e); beta = 3 and B = 18.5 are inputs chosen by the page) the folds lie
  at Da = 0.480168 <!-- claim: r2_P_Da_ignition --> (m1) and 0.452146 <!-- claim: r2_P_Da_extinction --> (m2), 0.028022 <!-- claim: r2_P_hysteresis_width --> apart. This is not the
  hysteresis of this tank: the cold state loses stability at 0.479089 <!-- claim: r2_P_Da3 -->, before its fold, and the hot state is unstable from
  0.784743 <!-- claim: r2_P_Da4 --> down to its fold. When Da falls past 0.784743 <!-- claim: r2_P_Da4 --> the tank oscillates, and the oscillation can end, with a fall to the cold state,
  before the fold at m2 is reached. The page does not compute where it ends; the lines M, S and SM agree with the second route to at most 1e-9 <!-- claim: r3_P_M_gap --> <!-- claim: r3_P_S_gap --> <!-- claim: r3_P_SM_gap -->.
- Every relative gap between the two computational routes in R1 to R5 is at most 1e-9 <!-- claim: r3_P_S_gap --> (here 5.7e-14 at worst, line S at the test condition).
- Of the 44 <!-- claim: r4_cells_total --> numeric fold and Hopf-point cells tested in Table 1, 39 <!-- claim: r4_cells_trunc --> equal the computed value cut off after the last printed digit,
  2 <!-- claim: r4_cells_round_only --> equal only the rounded value and 3 <!-- claim: r4_cells_neither --> match neither: as a rule the paper cuts off rather than rounds. The `Da*` column is not computed. The closest call between two verdicts is 0.0045 <!-- claim: r4_closest_call_halfunits --> half-units from a decision boundary. The region column matches in 7 <!-- claim: r4_regions_match --> of 7 cases
  and the printed signs of delta1 and delta2 in 12 <!-- claim: r5_sign_agree_printed --> of 12 <!-- claim: r5_sign_printed_total --> entries.
- Case 3, Da3 is printed "0.1039"; computed minus printed is -19.386 <!-- claim: r4_c3_Da3_halfunits --> half-units; the paper's own text (pp. 978-979) brackets the computed value and contradicts the printed one, so the page calls the printed value a
  misprint (the margins to the bracket are 0.00011 <!-- claim: r4_c3_Da3_minus_text_low --> and 0.000069 <!-- claim: r4_c3_text_high_minus_Da3 --> in Da).
  Case 4, s2 and Da4 are 27.984 <!-- claim: r4_c4_s2_halfunits --> and -4.408 <!-- claim: r4_c4_Da4_halfunits --> half-units from the printed entries;
  they are not reproduced, and the page names no cause.
- The braces of Eqs 31 and 32 have the opposite sign of the first Lyapunov coefficient at 12 <!-- claim: r5_sign_agree_l1 --> of 12 <!-- claim: r5_hopf_points -->
  Hopf points; case 6 is decided by a margin of 0.0158 <!-- claim: r5_c6_B_margin_to_delta1_zero --> in B from the delta1 = 0 line.
- Of the statements tested about the fifteen phase plots, 33 <!-- claim: r6_statements_reproduced --> of 33 <!-- claim: r6_statements_total --> are reproduced.
- With x2c = 0, 3 <!-- claim: r7_cases_same_region --> of the seven cases keep their printed region at gamma = 40; the other four <!-- claim: r7_critical_cases --> return to it at larger gamma, the last (case 7) at gamma 3790.5 <!-- claim: r7_gamma_all_same -->. Until gamma passes such a value there are Da at which these four do not have the kind of phase plot that their printed region gives (cases 6 and 7 have no limit cycle at gamma = 40), against the paper's expectation that the phase plots for infinite gamma "would be very close to those found for" gamma > 40 (p. 974). The page compares regions only: a case that keeps its region does not keep its Da values.
  At beta = 3 the lines M, S and SM lie 11.11 <!-- claim: r7_M_shift_g40_pct -->, 10.09 <!-- claim: r7_S_shift_g40_pct --> and 7.28 <!-- claim: r7_SM_shift_g40_pct --> % higher in B at gamma = 40 than in the limit.
- `pymrm.continuation` on the two-equation system brackets 4 <!-- claim: v5_brackets_containing_closed_form --> of 4 <!-- claim: v5_brackets_total -->
  closed-form folds and Hopf points.

## What pymrm adds

pymrm adds no capability here. The page uses closed forms for local bifurcation criteria and `solve_ivp` for cycles away from onset.
What pymrm supplies is checked tooling for the second routes (`find_roots`, `continuation`, `newton`, `check_jacobian`, `observed_orders`).

## Not claimed

That Eqs 31 to 33 hold at finite gamma; anything about Da*, the global bifurcation of Table 1's last column; that the classification is complete or
global; that a tank far from the lines changes region at finite gamma; that the slips in Eqs 9 and 10 affected Table 1; anything about the
earlier work and the paper's ref. for case 5, which were not read, or about distributed reactors; any agreement with an experiment (there are no data).

## Corrections

- 2026-12-23: said that the paper prints "closed forms for the folds (ignition and extinction), the Hopf points and the direction of the periodic branch". The folds have a formula (Eq 10); the Hopf conversions are roots of a printed cubic (Eqs 23 and 25 to 27), and the direction (Eqs 31 to 33) is printed for gamma to infinity only.
- 2026-12-23: said without a condition that the tank is "extinguished at the fold where the hot state ends". That holds when the hot state is stable up to its fold; in case 2 the paper has the jump to the cold state at Da*, before the fold (p. 977).
- 2026-12-23: said that the two routes share Eqs 3, 4 and 7 "and nothing else". For the direction of the periodic branch, the second route also takes the Hopf conversions from the first.
- 2027-01-01: said of the test condition that "the ignition point is 0.480168", "the extinction point 0.452146" and "the hysteresis 0.028022", and called the distances between the folds of Table 1's cases "Hysteresis widths". These are the folds and their distances. The test tank and cases 2, 3 and 4 lose the stability of the hot state before its fold, so the folds do not give their hysteresis. In the test tank and cases 3 and 4 the cold state, too, loses stability before its fold.
- 2027-01-01: said that "the catalogue names Hlavacek and Votruba as the origin of the analysis". The paper gives Liljenroth (1918), Van Heerden (1953), Bilous and Amundson (1955) and Aris and Amundson (1958) as the earlier work (p. 967) and credits Eqs 28, 29 and 31 to 33 and the classification to Poore.
- 2027-01-01: called the paper's remark on gamma > 40 "a qualitative statement the page does not test". The paper also expects the phase plots to be very close to those for infinite gamma (p. 974), and the page's own result contradicts this at some Da for the four cases that change region.
