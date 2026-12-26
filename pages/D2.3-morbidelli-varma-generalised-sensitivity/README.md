# D2.3: Morbidelli and Varma (1982, 1988), generalised parametric sensitivity and runaway

**In a cooled tube with a large heat of reaction and activation energy, the runaway boundary
hardly depends on which input is disturbed.** Morbidelli and Varma (1988), building on Lacey
(1983) and Boddington et al. (1983), put it at the ratio of heat release to cooling (Semenov
number psi) where the normalised relative sensitivity of the hot spot peaks. Recomputed for a
first-order reaction fed at coolant temperature T_a, the boundaries for psi, B, feed
temperature, eps and reaction order agree within 1 % above a dimensionless adiabatic rise B of
10.7 <!-- claim: r4_B_spread_1pct_eps0 -->, 15.2 <!-- claim: r4_B_spread_1pct_eps0p05 --> and
24.2 <!-- claim: r4_B_spread_1pct_eps0p1 --> at eps = R T_a/E = 0, 0.05 and 0.1. At B = 7, eps = 0.1
they differ almost threefold <!-- claim: r4_spread_ratio_B7_eps0p1 -->. The model is
pseudo-homogeneous; neither paper reports reactor measurements.

M. Morbidelli and A. Varma, "A generalized criterion for parametric sensitivity: application to
thermal explosion theory", *Chem. Eng. Sci.* **43**, 91-102 (1988), doi:10.1016/0009-2509(88)87129-X;
and "Parametric sensitivity and runaway in tubular reactors", *AIChE J.* **28**, 705-713 (1982),
doi:10.1002/aic.690280502. The page compares Tables 2 to 4 cell by cell and compares the boundary
with the Adler-Enig criterion used in the 1982 paper. The page works in the papers' dimensionless
groups.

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
- For criterion (1) at n = 1 and inlet temperature T^i = 1, the spread (largest minus smallest critical value, over the mean) over the five inputs crosses
  `1 %` at B = 10.661 <!-- claim: r4_B_spread_1pct_eps0 --> (`eps = 0`),
  15.202 <!-- claim: r4_B_spread_1pct_eps0p05 --> (`eps = 0.05`) and
  24.158 <!-- claim: r4_B_spread_1pct_eps0p1 --> (`eps = 0.1`), and crosses `0.1 %` at
  13.592 <!-- claim: r4_B_spread_01pct_eps0 -->, 19.962 <!-- claim: r4_B_spread_01pct_eps0p05 --> and
  33.350 <!-- claim: r4_B_spread_01pct_eps0p1 --> in the respective search brackets. For B = 20, ε = 0.05 the paper says that the curves "indicate the same value for ψc (up to three significant figures)" (p. 97); for its general claim it gives no tolerance. It says that for "even moderate
  values of B and ε^-1" the values are "virtually indistinguishable" (p. 99), that a region common to
  all inputs exists only where the maximum is very sharp (p. 100), that the maximum is very sharp for
  B > 7 and ε < 0.1 (p. 98), and that for B < 7 and ε > 0.1 intrinsic criteria "are not reliable"
  (pp. 100-101). Inside the range B > 7 and eps < 0.1 the inputs can still differ: at B = 8 the spread is
  7.4 % <!-- claim: r4_spread_B8_eps0 --> at ε = 0 and 28 % <!-- claim: r4_spread_B8_eps0p05 --> at
  ε = 0.05. The printed criterion (1) values in Table 3 show a spread at the test condition (B = 20,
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
  at B = 40. At smaller B the order changes: criterion (1) of the five inputs
  differs from the Adler-Enig value by -28 % <!-- claim: r3_gap1_eps0p1_B10_min --> to +6.2 % <!-- claim: r3_gap1_eps0p1_B10_max --> at `eps = 0.1`,
  B = 10, and by -88 % <!-- claim: r3_gap1_eps0p1_B7_min --> to -63 % <!-- claim: r3_gap1_eps0p1_B7_max --> at B = 7, so
  there the Adler-Enig value lies above the smallest critical value of criterion (1), and the five values differ, so no
  single boundary exists. Adler-Enig column: 8 <!-- claim: r3_ae_n_within --> of 11 <!-- claim: r3_ae_n_numeric -->
  cells within one half-unit; the misses lie at -2.2607 <!-- claim: r3_ae_hu_t2_B20 -->, -1.6925 <!-- claim: r3_ae_hu_t3_B40 --> and -1.0055 <!-- claim: r3_ae_hu_t3_B50 --> half-units. The printed slope `4.55` of the 1982 tangent isocline is
  5.9204 <!-- claim: P82_thetax_halfunits_455 --> half-units from the slope at the recomputed alpha_c,
  which rounds to the printed alpha_c.
- Table 4, read at T^i = 1 (the caption prints 0), has 33 <!-- claim: r4_t4_n_within --> of
  36 <!-- claim: r4_t4_n_numeric --> numeric cells within one half-unit. The row B = 10, eps = 0.1 holds
  3 <!-- claim: r4_t4_n_miss_row_a10 --> misses: psi^o, T^i and eps. For the 4 <!-- claim: r4_t4_n_dagger --> cells
  printed "No solution", the search finds one psi in each at which S* has a weak local maximum over B, far from the critical
  psi of the other inputs in its row: at psi = 0.38 <!-- claim: r4_t4_dag_psi_B0_min --> to 0.43 <!-- claim: r4_t4_dag_psi_B0_max --> for the
  three B^o cells, where the hot spot is still small, and at psi = 9635 <!-- claim: r4_t4_dag_psi_eps --> for the eps cell, where S* is
  small. These are not runaway points.
- At the test condition, criterion (1) psi_c for psi^o moves by 1.6e-10 <!-- claim: r5_psic_budget -->
  relative when the ODE tolerance, the difference step and the root tolerance change together, and
  the extrapolated pymrm tube result agrees within 0.019 <!-- claim: r5_psic_extrap_gap_over_err -->
  of its error estimate. The 1 % B crossing at eps = 0.1 moves by 1.03e-10 <!-- claim: r4_B_root_budget -->
  relative with a tighter root tolerance. At the flat peaks, a small objective deficit can accompany
  a difference of more than one half-unit in the critical value.

## Corrections

- 2026-12-23: stated that the paper's "B > 7 and ε < 0.1" (p. 98) "marks very sharp maxima, not
  agreement". The paper ties the sharp maximum to the region common to all inputs (p. 100) and limits
  its claim at small B (p. 99). Inside B > 7 the spread over the five inputs is still
  7.4 % <!-- claim: r4_spread_B8_eps0 --> at B = 8, ε = 0.
- 2026-12-23: stated "how far those values lie above the Adler-Enig boundary at the conditions tested".
  At small B most critical values of criterion (1) lie below it: at `eps = 0.1`, B = 7 they differ from
  it by -88 % <!-- claim: r3_gap1_eps0p1_B7_min --> to -63 % <!-- claim: r3_gap1_eps0p1_B7_max -->.
- 2026-12-23: stated "The rule behind the dagger is not stated." The paper gives the reason on p. 98
  (at small B and ε^-1 the maximum over psi may disappear); how many of the four cells have an interior maximum depends
  on the psi window.
- 2026-12-23: stated "The search finds a local maximum over B at a psi in the search window" for the
  cells printed "No solution", as if it were a boundary value the paper missed. The maxima are weak
  and lie far from the critical psi of the other inputs, so they are not runaway points.
- 2026-12-23: stated "Morbidelli and Varma (1988) instead define criticality through the sensitivity
  of the hot spot". Lacey (1983) and Boddington et al. (1983) already took the Semenov number of the
  most sensitive hot spot (1988 paper, p. 92); the 1988 paper normalises that sensitivity and extends
  it to every input.
- 2026-12-23: stated that Table 3 spreads the critical psi "over a factor of ten across its
  columns". That compares criterion (2) for two different inputs; within criterion (1), which the
  paper recommends (p. 100), the columns differ far less.
- 2026-12-23: stated "Their 1982 paper gives that boundary by one back-integration per" beta for n = 1. The paper does this for every positive reaction order (p. 705), one critical point per integration (p. 708); the page codes the construction for n = 1.
- 2026-12-23: Reuse advised calling "`model.ae_psi_c` the Adler-Enig boundary in one back-integration
  per" beta. `model.crit_row` and `model.ae_psi_c` need `find_roots` passed in, `ae_psi_c` searches
  over beta, and `model.ae_alpha_c` is the single back-integration.
- 2026-12-23: the data note of eq. 7 gave the exponent 2/3 inside the bracket. The paper prints
  it outside the bracket (p. 93); eq. 11 (p. 94) has it inside.
- 2026-12-26: stated that 28 of the 36 numeric cells of Table 4 lie within one half-unit. Five cells at eps = 0 (B^o at B = 20 and four at B = 30) counted as misses because the search had failed. With a denser scan and a smaller difference step for the rows B = 20 and B = 30 at eps = 0, the count is
  33 <!-- claim: r4_t4_n_within --> of 36 <!-- claim: r4_t4_n_numeric -->; the misses lie in the row B = 10, eps = 0.1.
- 2026-12-26: the docstring of `ae_psi_c` read `nan` as `the region (35a), (35b) of no runaway`. `nan` also stands for a critical psi above the search window and for two critical values, so it does not mean that runaway is impossible.
- 2026-12-26: stated "None of these uses the printed numbers." Some check values in V5 contain a printed number (`2.946`, `0.616` and `4.55`); the page names them.
- 2026-12-26: stated "both read from the page images at 300 dpi (the 1988 scan has an unusable text layer)". The 1982 pages were read at a lower resolution than the 1988 pages, and the text layer of the 1988 scan garbles symbols and equations but was not used.
- 2026-12-26: stated "The paper gives no tolerance." For B = 20, eps = 0.05 the paper says that the curves indicate the same value for psi_c up to three significant figures (p. 97); for its general claim it gives no tolerance.
- 2026-12-26: stated "Semenov's thermal explosion theory without reactant consumption has a sharp critical Semenov number, $\psi_c = e^{-1}$." That value is the limit of eps to 0; at finite eps the critical number is theta_M/h(theta_M) (p. 94).
- 2026-12-26: Reuse and R3 stated "a tube designed just below it can already be past the sensitivity boundary". At small B the five inputs have different critical values, so there is no single boundary; for low B and eps^-1 the paper advises to compute the normalised sensitivity to the input of interest directly (pp. 99, 101).
- 2026-12-26: Reuse stated "`sensitivities` gives the hot-spot sensitivities for the five model parameters". It returns d theta*/dp for (B, psi, eps, n, theta^i), each with the other four fixed; `model.to_t` converts them to s* and S* for the five inputs of the page.
- 2026-12-26: the docstring of `crit_row` read `nan` as `(no interior maximum)`. `nan` means that the search accepted no interior maximum: the objective is largest at an end of the window (a lower interior maximum can exist), or the search failed at a very narrow peak (eps = 0, B = 50, 60 and 100).

## Files

- `index.py` / `index.ipynb`: the page (paired with jupytext).
- `model.py`: the march with sensitivity equations, the paper's forward and adjoint routes, the
  critical-value search, the Adler-Enig routes and the pymrm tube with its discrete adjoint.
- `test_model.py`: fast checks (three routes, one psi_c check value, Adler-Enig two routes, tube).
- `data/`: the printed tables and constants (read from the page images, kept as strings), and the
  check values of a second route, each with a provenance sidecar.
