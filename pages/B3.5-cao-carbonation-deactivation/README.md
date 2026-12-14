# B3.5 CaO carbonation deactivation: does the temperature law carry its own fits?

**Finding.** Criado, Arias and Abanades (2018) propose, for the Grasa-Abanades decay curve (eq 1), a three-constant law (eq 6) for the same temperatures as their per-temperature fits. Eq 6 ties the two fit parameters together: k(T) X_r(T) = alpha_k beta_r =
0.0265 <!-- claim: r1_ak_br --> at every temperature. The note's own fits (the table inside its Figure 2) do not obey
that tie: their k X_r runs from 0.0255 <!-- claim: r2_kxr_T550 --> (550 C) to 0.0438 <!-- claim: r2_kxr_T650 -->
(650 C), and one common product needs the cells moved by 9.8 <!-- claim: r2_lambda_tie --> log half-widths of their
printed digits. No (alpha_k, beta_r, E_h) reproduces the table within 30 <!-- claim: r2_lambda_all --> half-widths.
That larger number is not the tie: the k column alone, fitted by alpha_k exp(E_h/RT) without X_r, needs
30.30 <!-- claim: r2_lambda_k_only --> (k at 650, 550 and 450 C does not lie on one Arrhenius line). The yardstick is the
rounding of the printed digits; the note prints no fit uncertainty. Over N = 1 to 10, the cycles the note measured, eq 6 tracks those fits
to 12 % <!-- claim: r3_gapwin_max --> at worst (450 C) and 6 % <!-- claim: r3_gapwin_T650 --> at 650 C. At 650 and 725 C
the gap sits in the asymptote X_r, which eq 6 puts 35 % <!-- claim: r3_gapinf_T650 --> lower than the 650 C fit and
which the window dilutes, because the decaying term exceeds the residual there (the smallest N* is
22.03 <!-- claim: r3_nstar_min -->). At 550 and 450 C the asymptote gap is 0.61 <!-- claim: r3_ratio_T550 --> and
1.10 <!-- claim: r3_ratio_T450 --> times the window gap: there the two sets differ in k. Eq 6 is a correlation for N up to 10 in 450-725 C; the
note does not pin the long-cycle capacity.

**Source.** Read in full: Y. A. Criado, B. Arias, J. C. Abanades, Ind. Eng. Chem. Res. 57(37), 12595-12599 (2018),
doi 10.1021/acs.iecr.8b02111 (reprint route). Origin, checked after the build: G. S. Grasa, J. C. Abanades, Ind. Eng.
Chem. Res. 45, 8846-8851 (2006), doi 10.1021/ie0606946. Its p. 8850 prints eq 1 (as its eq 5), k = 0.52 and X_r = 0.075
(Table 1), and integrates with the minus sign and X = 1 at N = 0 (eq 4) that the page chooses for the note's eq 5.

**What the page computes.**

- R1: eq 5 follows from eqs 2 to 4; eq 6 is its integral only with a minus sign and X(0) = 1, both CHOSEN. With the
  printed sign and X(0) = 1 (chosen) eq 5 has a pole N_p below N = 2 at all 5 <!-- claim: r1_count_Np_below_2 --> temperatures (largest
  1.185 <!-- claim: r1_Np_T725 -->). A theta-method march of eq 5 with `pymrm.newton` reproduces eq 6.
- R2: the table against eq 6's structure, with the rounding of its printed digits:
  rho = 1.625 <!-- claim: r2_rho --> (a common k X_r needs rho no larger than one),
  3 <!-- claim: r2_count_consistent --> of 10 cells
  meet eq 6 within its rounding box, and the Arrhenius slopes of the two columns differ (30238
  <!-- claim: r2_E_k --> and 39272 <!-- claim: r2_E_xr --> J/mol, least squares) where eq 6 has one energy.
- R3: the window N = 1 to 10 against the asymptote X_r, and N* at every temperature.
- R4: at 650 C the largest relative difference over ten cycles between the note's 5 min capacity fit and the
  2006 values it quotes is 3.2 % <!-- claim: r4_gap_max -->; X_r of that capacity is 2.14 <!-- claim: r4_ratio_tab --> times
  the table's X_r of the end-of-fast-stage capacity and 3.28 <!-- claim: r4_ratio_eq6 --> times eq 6's.

**Validation.** The march against eq 6 after Richardson, a step ladder with observed orders near 2 and a round-off
companion exact for any theta, the pole against scipy's DOP853, and the check values of `data/check_values.csv`
asserted before the first result. Every claim has a break-table row that fails it, or is labelled structural.

**Data.** `data/criado-2018-fig2-table.csv`: the ten printed numbers of the table inside the Figure 2 image, read
from a 300 ppi render, not digitised. No marker or curve of Figures 1 to 3 is read.

**Files.** `index.py` (paired with `index.ipynb`), `closed_form.py` (eqs 1 and 6, the rounding tests and the second
routes), `model.py` (the theta march of eq 5 with `pymrm.newton`), `test_model.py`, `meta.yaml`, `data/`.
