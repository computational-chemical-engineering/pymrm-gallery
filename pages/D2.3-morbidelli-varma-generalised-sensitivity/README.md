# D2.3: Morbidelli and Varma (1982, 1988), generalised parametric sensitivity and runaway

M. Morbidelli and A. Varma, "A generalized criterion for parametric sensitivity: application to
thermal explosion theory", *Chem. Eng. Sci.* **43**, 91-102 (1988), doi:10.1016/0009-2509(88)87129-X;
and "Parametric sensitivity and runaway in tubular reactors", *AIChE J.* **28**, 705-713 (1982),
doi:10.1002/aic.690280502. The page tests the 1988 claim that the runaway boundary of a cooled
plug-flow tube (the Semenov number psi_c of the largest hot-spot sensitivity) is the same whichever
input is perturbed, recomputes all 154 printed critical values cell by cell, and compares the
boundary with the Adler-Enig criterion of the 1982 paper. Neither paper prints data or a physical
value; the page works in the papers' dimensionless groups.

## Findings

- Tables 2 and 3: 63 <!-- claim: r2_t2_n_within --> of 69 <!-- claim: r2_t2_n_numeric --> and
  57 <!-- claim: r2_t3_n_within --> of 67 <!-- claim: r2_t3_n_numeric --> numeric sensitivity cells
  lie within one half-unit of the printed digit; at B of 20 and above, 20 <!-- claim: r2_t2_n_within_Bge20 -->
  of 20 and 39 <!-- claim: r2_t3_n_within_Bge20 --> of 40. Of the misses,
  15 <!-- claim: r2_n_miss_Ble10 --> are at B of 10 or less, most on maxima so flat that the
  printed digit is undecidable.
- The five inputs give one psi_c to 1 % only from B = 10.661 <!-- claim: r4_B_spread_1pct_eps0 -->
  (eps = 0), 15.202 <!-- claim: r4_B_spread_1pct_eps0p05 --> (eps = 0.05) and
  24.158 <!-- claim: r4_B_spread_1pct_eps0p1 --> (eps = 0.1), and to 0.1 % from
  13.592 <!-- claim: r4_B_spread_01pct_eps0 -->, 19.962 <!-- claim: r4_B_spread_01pct_eps0p05 --> and
  33.350 <!-- claim: r4_B_spread_01pct_eps0p1 -->. The paper's region "B > 7 and eps < 0.1" (p. 98)
  is not where the five choices agree. At the test condition (B = 20, eps = 0.1) the spread is
  2.7555 % <!-- claim: r4_spread_T -->.
- Figs. 3 and 4 (B = 20, eps = 0.05): all 5 <!-- claim: r1_n_round_a_0617 --> absolute-sensitivity maxima
  round to the boxed 0.617, but only 1 <!-- claim: r1_n_round_S_0616 --> of the five normalised ones
  rounds to the boxed 0.616; none (0 <!-- claim: r1_n_round_fig7_200 -->) of the Fig. 7 maxima rounds
  to the boxed B_c = 20.0 at the rounded psi = 0.616.
- The generalised psi_c lies above the Adler-Enig value by 1.4476 % <!-- claim: r3_gap_eps0p1_B20_min -->
  to 6.9788 % <!-- claim: r3_gap_eps0p1_B20_max --> at eps = 0.1, B = 20, and by
  0.47979 % <!-- claim: r3_gap_eps0p1_B40_min --> to 0.54688 % <!-- claim: r3_gap_eps0p1_B40_max -->
  at B = 40. Adler-Enig column: 8 <!-- claim: r3_ae_n_within --> of 11 <!-- claim: r3_ae_n_numeric -->
  cells within one half-unit. The 1982 tangent isocline 4.55 is
  5.9204 <!-- claim: P82_thetax_halfunits_455 --> half-units from the value the printed alpha_c implies.
- Table 4 (read at T^i = 1, not the caption's 0): 28 <!-- claim: r4_t4_n_within --> of
  36 <!-- claim: r4_t4_n_numeric --> numeric cells within one half-unit; the model has a maximum at
  every cell printed "No solution" (0 <!-- claim: r4_t4_n_dagger_match --> of them match).

## Files

- `index.py` / `index.ipynb`: the page (paired with jupytext).
- `model.py`: the march with sensitivity equations, the paper's forward and adjoint routes, the
  critical-value search, the Adler-Enig routes and the pymrm tube with its discrete adjoint.
- `test_model.py`: fast checks (three routes, one psi_c check value, Adler-Enig two routes, tube).
- `data/`: the printed tables and constants (read from the page images, kept as strings), and the
  check values of a second route, each with a provenance sidecar.
