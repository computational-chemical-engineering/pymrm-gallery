# D2.3: Morbidelli and Varma (1982, 1988), generalised parametric sensitivity and runaway

M. Morbidelli and A. Varma, "A generalized criterion for parametric sensitivity: application to
thermal explosion theory", *Chem. Eng. Sci.* **43**, 91-102 (1988), doi:10.1016/0009-2509(88)87129-X;
and "Parametric sensitivity and runaway in tubular reactors", *AIChE J.* **28**, 705-713 (1982),
doi:10.1002/aic.690280502. The page tests the 1988 claim that the runaway boundary of a cooled
plug-flow tube (the Semenov number psi_c of the largest hot-spot sensitivity) is the same whichever
input is perturbed in cases of practical interest, compares Tables 2 to 4 cell by cell, and
compares the boundary with the Adler-Enig criterion used in the 1982 paper. Neither paper reports
experimental data or physical reactor parameters; the page works in the papers' dimensionless groups.

## Findings

- Tables 2 and 3: 63 <!-- claim: r2_t2_n_within --> of 69 <!-- claim: r2_t2_n_numeric --> and
  57 <!-- claim: r2_t3_n_within --> of 67 <!-- claim: r2_t3_n_numeric --> numeric sensitivity cells
  lie within one half-unit of the printed digit; at B of 20 and above, 20 <!-- claim: r2_t2_n_within_Bge20 -->
  of 20 <!-- claim: r2_t2_n_Bge20 --> and 39 <!-- claim: r2_t3_n_within_Bge20 --> of
  40 <!-- claim: r2_t3_n_Bge20 -->. Of the 16 <!-- claim: r2_n_miss --> misses,
  15 <!-- claim: r2_n_miss_Ble10 --> are at B of 10 or less; at these the objective at the
  printed psi_c is within 3.9e-4 <!-- claim: r2_miss_deficit_max15 --> of its maximum. The remaining miss
  (Table 3, B = 30, B0(2)) is within 1.1e-3 <!-- claim: r2_miss_deficit_max --> and is the only
  miss at B of 20 or more, 1.022 <!-- claim: r2_miss_Bge20_hu --> half-units from the printed digit.
- For criterion (1) at n = 1 and inlet temperature T^i = 1, the spread over the five inputs crosses
  `1 %` at B = 10.661 <!-- claim: r4_B_spread_1pct_eps0 --> (`eps = 0`),
  15.202 <!-- claim: r4_B_spread_1pct_eps0p05 --> (`eps = 0.05`) and
  24.158 <!-- claim: r4_B_spread_1pct_eps0p1 --> (`eps = 0.1`), and crosses `0.1 %` at
  13.592 <!-- claim: r4_B_spread_01pct_eps0 -->, 19.962 <!-- claim: r4_B_spread_01pct_eps0p05 --> and
  33.350 <!-- claim: r4_B_spread_01pct_eps0p1 --> in the respective search brackets. For this general statement the paper names no tolerance: it calls the choices "virtually indistinguishable" for "even moderate
  values of B and ε^-1" (p. 99), and its "B > 7 and ε < 0.1" (p. 98) marks very sharp maxima, not
  agreement. The printed criterion (1) values in Table 3 show a spread at the test condition (B = 20,
  `eps = 0.1`). The computed spread is 2.7555 % <!-- claim: r4_spread_T -->.
- Figs. 3 and 4 (B = 20, `eps = 0.05`): all 5 <!-- claim: r1_n_round_a_0617 --> absolute-sensitivity maxima
  round to the boxed `0.617`, but only 1 <!-- claim: r1_n_round_S_0616 --> of the five normalised ones
  rounds to the boxed `0.616`; the Ti, eps and n curves miss it by
  1.03 <!-- claim: r1_hu_S_min_nonB0 --> to 1.10 <!-- claim: r1_hu_S_max_nonB0 --> half-units, the B0 curve by
  1.92 <!-- claim: r1_hu_S_B0 -->; none (0 <!-- claim: r1_n_round_fig7_200 -->) of the Fig. 7 maxima rounds
  to the boxed `B_c = 20.0` at the rounded `psi = 0.616`.
- The generalised psi_c lies above the Adler-Enig value by 1.4476 % <!-- claim: r3_gap_eps0p1_B20_min -->
  to 6.9788 % <!-- claim: r3_gap_eps0p1_B20_max --> at `eps = 0.1`, B = 20, and by
  0.47979 % <!-- claim: r3_gap_eps0p1_B40_min --> to 0.54688 % <!-- claim: r3_gap_eps0p1_B40_max -->
  at B = 40. Adler-Enig column: 8 <!-- claim: r3_ae_n_within --> of 11 <!-- claim: r3_ae_n_numeric -->
  cells within one half-unit; the misses lie at -2.2607 <!-- claim: r3_ae_hu_t2_B20 -->, -1.6925 <!-- claim: r3_ae_hu_t3_B40 --> and -1.0055 <!-- claim: r3_ae_hu_t3_B50 --> half-units. The printed slope `4.55` of the 1982 tangent isocline is
  5.9204 <!-- claim: P82_thetax_halfunits_455 --> half-units from the slope at the recomputed alpha_c,
  which rounds to the printed alpha_c.
- Table 4, read at T^i = 1 (the caption prints 0), has 28 <!-- claim: r4_t4_n_within --> of
  36 <!-- claim: r4_t4_n_numeric --> numeric cells within one half-unit. The search finds a local
  maximum over B at a psi in the search window for each of the 4 <!-- claim: r4_t4_n_dagger --> cells
  printed "No solution" (0 <!-- claim: r4_t4_n_dagger_match --> of the 4 <!-- claim: r4_t4_n_dagger --> match).
- At the test condition, criterion (1) psi_c for psi^o moves by 1.6e-10 <!-- claim: r5_psic_budget -->
  relative when the ODE tolerance, the difference step and the root tolerance change together, and
  the extrapolated pymrm tube result agrees within 0.019 <!-- claim: r5_psic_extrap_gap_over_err -->
  of its error estimate. The 1 % B crossing at eps = 0.1 moves by 1.03e-10 <!-- claim: r4_B_root_budget -->
  relative with a tighter root tolerance. At the flat peaks, a small objective deficit can accompany
  a difference of more than one half-unit in the critical value.

## Files

- `index.py` / `index.ipynb`: the page (paired with jupytext).
- `model.py`: the march with sensitivity equations, the paper's forward and adjoint routes, the
  critical-value search, the Adler-Enig routes and the pymrm tube with its discrete adjoint.
- `test_model.py`: fast checks (three routes, one psi_c check value, Adler-Enig two routes, tube).
- `data/`: the printed tables and constants (read from the page images, kept as strings), and the
  check values of a second route, each with a provenance sidecar.
