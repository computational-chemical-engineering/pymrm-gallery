# D2.4: Multiplicity & ignition/extinction, what Uppal, Ray and Poore's criteria decide for the CSTR

Uppal, Ray and Poore (1974) print a formula for the folds (ignition and extinction), a cubic for the Hopf points and, for
gamma to infinity, the direction of the periodic branch of a cooled CSTR with a first-order reaction, and a table of seven numerical cases. This page computes selected printed
criteria, computes the same quantities by independent routes, and counts the tested Table 1 cells that agree.

- **Structures:** `S1` (two ODEs in time, a lumped CSTR)
- **Reference:** the catalogue names Hlavacek and Votruba as the origin of the analysis; they were **not consulted**. The page reads
  A. Uppal, W. H. Ray and A. B. Poore, *Chem. Eng. Sci.* 29(4), 967-985 (1974), doi 10.1016/0009-2509(74)80089-8, in full from the page
  images (Eqs 1 to 33, Table 1, the figure captions). The page says nothing about distributed reactors.
- **Data:** Table 1 and the printed caption and text values, transcribed from the page images as strings; no figure is digitised and
  no PDF or page image is stored
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The paper's analytic criteria agree with an independent computation on its model to a relative gap of at most 1e-9 <!-- claim: r1_fold_gap --> at the points tested,
once two typesetting slips in Eqs 9 and 10 are corrected. Of the 44 <!-- claim: r4_cells_total --> fold and Hopf-point cells compared in Table 1, 21 <!-- claim: r4_cells_round --> round to the printed entry
and 20 <!-- claim: r4_cells_trunc_only --> match by truncation only; 3 <!-- claim: r4_cells_neither --> match neither: case 3 Da3, which the paper's text (pp. 978-979) contradicts, and case 4 s2 with Da4,
not reproduced, cause undetermined (the `Da*` column is not computed).**

- At a test condition of the page (gamma = 20 and x2c = -2 as in the paper's Fig. 2(e); beta = 3 and B = 18.5 are inputs chosen by the page) the ignition point is 0.480168 <!-- claim: r2_P_Da_ignition -->,
  the extinction point 0.452146 <!-- claim: r2_P_Da_extinction --> and the hysteresis 0.028022 <!-- claim: r2_P_hysteresis_width --> wide
  in Da; the lines M, S and SM agree with the second route to at most 1e-9 <!-- claim: r3_P_M_gap --> <!-- claim: r3_P_S_gap --> <!-- claim: r3_P_SM_gap -->.
- Every relative gap between the two computational routes in R1 to R5 is at most 1e-9 <!-- claim: r3_P_S_gap --> (here 5.7e-14 at worst, line S at the test condition).
- Of the 44 <!-- claim: r4_cells_total --> numeric fold and Hopf-point cells tested in Table 1, 21 <!-- claim: r4_cells_round --> equal the rounded closed-form values, 20 <!-- claim: r4_cells_trunc_only -->
  more equal only their truncations, and 3 <!-- claim: r4_cells_neither --> match neither. The closest call between rounding and truncation is 0.0045 <!-- claim: r4_closest_call_halfunits --> half-units from a decision boundary. The region column matches in 7 <!-- claim: r4_regions_match --> of 7 cases
  and the printed signs of delta1 and delta2 in 12 <!-- claim: r5_sign_agree_printed --> of 12 <!-- claim: r5_sign_printed_total --> entries.
- Case 3, Da3 is printed "0.1039"; computed minus printed is -19.386 <!-- claim: r4_c3_Da3_halfunits --> half-units; the paper's own text (pp. 978-979) brackets the computed value and contradicts the printed one, so the page calls the printed value a
  misprint (the margins to the bracket are 0.00011 <!-- claim: r4_c3_Da3_minus_text_low --> and 0.000069 <!-- claim: r4_c3_text_high_minus_Da3 --> in Da).
  Case 4, s2 and Da4 are 27.984 <!-- claim: r4_c4_s2_halfunits --> and -4.408 <!-- claim: r4_c4_Da4_halfunits --> half-units from the printed entries;
  they are not reproduced, and the page names no cause.
- The braces of Eqs 31 and 32 have the opposite sign of the first Lyapunov coefficient at 12 <!-- claim: r5_sign_agree_l1 --> of 12 <!-- claim: r5_hopf_points -->
  Hopf points; case 6 is decided by a margin of 0.0158 <!-- claim: r5_c6_B_margin_to_delta1_zero --> in B from the delta1 = 0 line.
- Of the statements tested about the fifteen phase plots, 33 <!-- claim: r6_statements_reproduced --> of 33 <!-- claim: r6_statements_total --> are reproduced.
- With x2c = 0, 3 <!-- claim: r7_cases_same_region --> of the seven cases keep their printed region at gamma = 40; the other four return to it at larger gamma, the last (case 7) at gamma 3790.5 <!-- claim: r7_gamma_all_same -->. At beta = 3 the lines M, S and SM lie 11.11 <!-- claim: r7_M_shift_g40_pct -->, 10.09 <!-- claim: r7_S_shift_g40_pct --> and 7.28 <!-- claim: r7_SM_shift_g40_pct --> % higher in B at gamma = 40 than in the limit; p. 974 calls this dependence slight.
- `pymrm.continuation` on the two-equation system brackets 4 <!-- claim: v5_brackets_containing_closed_form --> of 4 <!-- claim: v5_brackets_total -->
  closed-form folds and Hopf points.

## What pymrm adds

pymrm adds no capability here. The page uses closed forms for local bifurcation criteria and `solve_ivp` for cycles away from onset.
What pymrm supplies is checked tooling for the second routes (`find_roots`, `continuation`, `newton`, `check_jacobian`, `observed_orders`).

## Not claimed

That Eqs 31 to 33 hold at finite gamma; anything about Da*, the global bifurcation of Table 1's last column; that the classification is complete or
global; that the paper is wrong at large gamma; that the slips in Eqs 9 and 10 affected Table 1; anything about Hlavacek and Votruba, the
paper's ref. for case 5 or distributed reactors; any agreement with an experiment (there are no data).

## Corrections

- 2026-12-23: said that the paper prints "closed forms for the folds (ignition and extinction), the Hopf points and the direction of the periodic branch". The folds have a formula (Eq 10); the Hopf conversions are roots of a printed cubic (Eqs 23 and 25 to 27), and the direction (Eqs 31 to 33) is printed for gamma to infinity only.
- 2026-12-23: said without a condition that the tank is "extinguished at the fold where the hot state ends". That holds when the hot state is stable up to its fold; in case 2 the paper has the jump to the cold state at Da*, before the fold (p. 977).
- 2026-12-23: said that the two routes share Eqs 3, 4 and 7 "and nothing else". For the direction of the periodic branch, the second route also takes the Hopf conversions from the first.
