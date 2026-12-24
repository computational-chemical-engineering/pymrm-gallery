# B3.5 CaO carbonation deactivation: one temperature law against the measured points

**The law of Criado, Arias and Abanades (2018) for the capacity of a CaO sorbent after repeated use, three constants for 450 to 725 °C, describes their points nearly as well as the constants they print for each temperature (rms error in conversion 0.022 <!-- claim: r5_rms_abs_eq6 --> against 0.020 <!-- claim: r5_rms_abs_table -->), although the two sets of constants disagree.**
Neither set is the best fit to these points: refitted here, one law of this form reaches 0.014 <!-- claim: r5_rms_abs_law --> and separate constants per temperature reach 0.011 <!-- claim: r5_rms_abs_each -->.
The law fixes k X_r (deactivation constant times residual conversion) at 0.0265 <!-- claim: r1_ak_br -->; the printed constants give 0.0255 <!-- claim: r2_kxr_T550 --> to 0.0438 <!-- claim: r2_kxr_T650 -->, a spread that random scatter of 5 % in the points can cause.
Both sets are for the end of the fast carbonation stage and at most ten cycles, where their curves lie within 12 % <!-- claim: r3_gapwin_max --> of each other.
Neither gives the capacity after many cycles, which depends on X_r: at 650 °C their X_r differ by 35 % <!-- claim: r3_gapinf_T650 -->.

**Source.** Read in full: Y. A. Criado, B. Arias, J. C. Abanades, Ind. Eng. Chem. Res. 57(37), 12595-12599 (2018),
doi 10.1021/acs.iecr.8b02111 (reprint route). Origin, checked after the build: G. S. Grasa, J. C. Abanades, Ind. Eng.
Chem. Res. 45, 8846-8851 (2006), doi 10.1021/ie0606946. Its p. 8850 prints eq 1 (as its eq 5), k = 0.52 and X_r = 0.075
(Table 1, first row, a compilation of several limestones), and gives the decay with a minus sign (eq 3) and from X = 1 at
N = 0 (eq 4), the sign and start under which the note's eq 5 gives eq 6.

**What the page computes.**

- R1: does eq 6 follow from eqs 2 to 5? Not from all of them. It is the integral of eq 5 with a minus sign, which eqs 4
  and 5 leave out, and with X = 1 at N = 0 at every temperature. Eqs 2 and 3 instead make the conversion proportional to
  h(T) at every cycle, with X(450 °C)/X(725 °C) = 0.26 <!-- claim: r1_ratio_h -->; eq 6 gives 0.43 <!-- claim: r1_ratio_eq6_N1 --> at N = 1
  and 0.28 <!-- claim: r1_ratio_eq6_N10 --> at N = 10. With the printed sign and X(0) = 1 eq 5 has a pole N_p below N = 2 at all
  5 <!-- claim: r1_count_Np_below_2 --> temperatures (largest 1.185 <!-- claim: r1_Np_T725 -->). A theta-method march of eq 5 with
  `pymrm.newton` reproduces eq 6.
- R2: the table against eq 6's structure, with the rounding of its printed digits:
  rho = 1.625 <!-- claim: r2_rho --> (a common k X_r needs rho no larger than one),
  3 <!-- claim: r2_count_consistent --> of 10 cells
  meet eq 6 within its rounding box, and the Arrhenius slopes of the two columns differ (30238
  <!-- claim: r2_E_k --> and 39272 <!-- claim: r2_E_xr --> J/mol, least squares) where eq 6 has one energy.
  One common product needs the cells moved by 9.8 <!-- claim: r2_lambda_tie --> log half-widths of their digits, all three constants
  together 30 <!-- claim: r2_lambda_all -->, a number set by the k column. If the k that end in 0 or 5 were rounded to steps of 0.05,
  these are 6.5 <!-- claim: r2_lambda_tie_step005 --> and 7.2 <!-- claim: r2_lambda_k_step005 -->. The test compares with rounding only and
  does not judge eq 6 (see R5).
- R3: the two sets within N = 1 to 10. At 650 °C the 35 % <!-- claim: r3_gapinf_T650 --> gap in X_r alone would shift the curve by
  about 11 % <!-- claim: r3_gapwin_xr_T650 -->, because the decaying term is still the larger one (the smallest N* is
  22.03 <!-- claim: r3_nstar_min -->); eq 6's lower k offsets part of that, which leaves 6 % <!-- claim: r3_gapwin_T650 -->. At 550 and 450 °C the
  gap comes mainly from k (6 % <!-- claim: r3_gapwin_k_T550 --> and 10 % <!-- claim: r3_gapwin_k_T450 --> from k alone,
  1 % <!-- claim: r3_gapwin_xr_T550 --> and 3 % <!-- claim: r3_gapwin_xr_T450 --> from X_r alone), although at 450 °C X_r differs too, by
  14 % <!-- claim: r3_gapinf_T450 -->.
- R4: at 650 C the largest relative difference over ten cycles between the note's 5 min capacity fit and the
  2006 values it quotes is 3.2 % <!-- claim: r4_gap_max -->; X_r of that capacity is 2.14 <!-- claim: r4_ratio_tab --> times
  the table's X_r of the end-of-fast-stage capacity and 3.28 <!-- claim: r4_ratio_eq6 --> times eq 6's.
- R5: the 50 markers of Figure 2. Sums of squares: eq 6 as printed 0.0236 <!-- claim: r5_ss_abs_eq6 --> (3 constants), the note's
  table 0.0199 <!-- claim: r5_ss_abs_table --> (10), one refitted law of eq 6's form 0.0100 <!-- claim: r5_ss_abs_law --> (3), separate refits
  0.0065 <!-- claim: r5_ss_abs_each --> (10). Relative to the points the rms error is 15 % <!-- claim: r5_rms_rel_eq6 --> for eq 6 and
  12 % <!-- claim: r5_rms_rel_table --> for the table; the largest miss of eq 6 is 39 % <!-- claim: r5_eq6_maxdev --> (450 °C, N = 2). Points
  on eq 6 with 5 % random scatter, refitted per temperature, break the tie beyond the rounding in
  100 <!-- claim: r5_scatter_count_broken --> of 100 trials, and by at least as much as the note's table (rho) in
  82 % <!-- claim: r5_scatter_share_rho -->.

**Validation.** The march against eq 6 after Richardson, a step ladder with observed orders near 2 and a round-off
companion exact for any theta, the pole against scipy's DOP853, and the check values of `data/check_values.csv`
asserted before the first result. The points of Figure 2 are checked against Figure 3.
Every claim has a break-table row that fails it.

**Data.** `data/criado-2018-fig2-table.csv`: the ten printed numbers of the table inside the Figure 2 image, read
from a 300 ppi render, not digitised. `data/criado-2018-fig2-markers.csv`: the 50 markers of Figure 2, digitised from the
600 ppi image in the PDF (error 0.002 in conversion, 0.004 for three partly hidden markers).

**Files.** `index.py` (paired with `index.ipynb`), `closed_form.py` (eqs 1 and 6, the rounding tests, the fits to
the points and the second routes), `model.py` (the theta march of eq 5 with `pymrm.newton`), `test_model.py`, `meta.yaml`, `data/`.

## Corrections

- 2026-12-24: said that at 650 °C the gap in `X_r` alone would shift the curve by "11 % at most". The value is 11.08 % <!-- claim: r3_gapwin_xr_T650 -->, so it is about 11 %.
- 2026-12-23: the page said that putting another sorbent's (k, X_r) table in the CSV lets the tests of R2 say whether the law
  can carry it. The notebook stops on other numbers, and the tests reject a sorbent that obeys the law as soon as its points
  scatter. The law is judged by fitting it to the measured points.
- 2026-12-23: the headline was that the note's own fits do not obey the tie k X_r = constant of eq 6. That is so, but it is
  by itself no evidence against eq 6: scatter in the points alone gives such a mismatch.
- 2026-12-23: the page said that it cannot test eq 6 against the data because the points are not printed. They are plotted in
  Figures 2 and 3 and can be read to about 0.002.
- 2026-12-23: the opening did not say which capacity eq 6 gives, and models.yaml called it the CO2 carrying capacity per cycle.
  It is the conversion at the end of the fast carbonation stage, which is smaller than the 5 min capacity.
- 2026-12-23: the advice for a looping reactor gave the temperature and cycle range of eq 6, but not the sorbent, the
  calcination or the error against the measured points (up to 39 % <!-- claim: r5_eq6_maxdev -->). The 12 % <!-- claim: r3_gapwin_max --> on the page is the distance to the note's
  fits. The constants are for one limestone, calcined at 900 °C in air.
- 2026-12-23: the page handed eq 6 to the pages `B3.10` and `I1.8`. Both are chemical looping with metal-oxide oxygen
  carriers, so a law for CaO is of no use there; it is for a calcium-looping model.
- 2026-12-23: the page said that the note prints no X_N at any temperature but 650 °C. Figure 1a plots the conversion of
  cycle 2 up to 300 s at all five temperatures; this page does not read it.
- 2026-12-23: the page answered "does eq 6 follow from eqs 2 to 5" with a minus sign and a chosen start X(0) = 1. The start
  is that of eq 6 itself, and it conflicts with eqs 2 and 3, which make the conversion proportional to h(T).
- 2026-12-23: the page said that at 550 and 450 °C the two sets differ in k. The gap within ten cycles comes mainly from k,
  but at 450 °C X_r differs by 14 %, more than k. At 650 °C the small gap is due to the lower k of eq 6 as well as to dilution.
