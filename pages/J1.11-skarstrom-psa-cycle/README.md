# J1.11: Skarstrom's purge rule, where equilibrium theory puts the boundary of a PSA cycle

Skarstrom's 1960 patent (US 2,944,627) sizes the purge of a heatless air drier with one balance, R = (R + D)/(P1/P0)
(column 9), equating the actual volume of low-pressure purge with that of the high-pressure total primary effluent, which the trace model identifies with feed-step throughput.
Ruthven (1984, section 11.3) prints the equilibrium theory of the same four-step cycle (eqs. 11.5 to 11.9) and its
critical purge to feed ratio only as curves (Fig. 11.20a), a rule of thumb ("between one and two times the volume of the
feed stream", p. 362) and a parameter set for CO2 in helium on silica gel (Table 11.5). This page derives the boundary
in closed form, finds it again as an extrapolated root of the one-cycle patch drift in pymrm, and compares it with the
purge target from the finite-rate cyclic steady state.

- **Structures:** `S4` (the transient bed through a four-step cycle) and `S7` (gas and adsorbed phases coupled by a linear
  driving force in an `(n, 2)` layout, and two beds coupled through the purge)
- **References:** C. W. Skarstrom, US Patent 2,944,627 (1960), read from the page images; D. M. Ruthven, *Principles of
  Adsorption and Adsorption Processes*, Wiley 1984, section 11.3, pp. 361 to 368, read from the page images. The four
  originals Ruthven cites (Shendalman and Mitchell 1972, Chan, Hill and Wong 1981, Mitchell and Shendalman 1973, Raghavan,
  Hassan and Ruthven 1984) are cited, not consulted. No PDF and no page image is stored in the repository.
- **Data:** printed strings from Ruthven's Table 11.5, the Fig. 11.21 caption, the Fig. 11.22 legend and the patent's
  worked examples; independent check values of a second route; and digitised Fig. 11.20(a) points for the overlay and its
  deviation comparisons. The patent prints no isotherm, so none of its figures is rebuilt.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Skarstrom's balance is the beta' -> 0 limit of the equilibrium boundary for a trace key component with a linear
isotherm (the gas holds a vanishing fraction of the key component). Ruthven's equations put the boundary at
gamma_c = (P_H/P_L)^beta' feed volumes by actual volume (CHOSEN) (derived by the page; Ruthven plots
only curves): 1.0150 <!-- claim: r2_gcrit_co2 --> (1.0145 <!-- claim: r2_gcrit_co2_lo --> to 1.0156 <!-- claim: r2_gcrit_co2_hi --> over the printed digits of Table 11.5) for his CO2 system, 1.0001 <!-- claim: r2_gcrit_air --> for his
air drier (the balance is short by 0.00012 <!-- claim: r2_excess_air --> there), and 1.688 <!-- claim: r2_weak --> for a
chosen weakly adsorbed case, where Skarstrom's rule supplies 59 % <!-- claim: r2_share -->. A pymrm solution finds the
boundary there as the extrapolated root of the one-cycle drift: for the CO2 case it is within
1e-8 <!-- claim: r3_root_gap_to_closed_form --> of the closed form and at least 0.01 <!-- claim: r3_root_above_skarstrom -->
above 1 (with the pressure steps frozen it extrapolates to 1 to the displayed precision on the shortened ladder). At cyclic
steady state for the equilibrium CO2 case (Pe = infinity), a tenth more purge than the boundary meets the cleaning
criterion (relative product concentration below 1e-4 <!-- claim: r4_phi_110_max --> on the tested grids) and a tenth less
meets the filling criterion (above 1e-2 <!-- claim: r4_phi_090_min -->); at Skarstrom's equality the closed form gives a
product-to-feed key-component concentration ratio of 0.0054 <!-- claim: r4_G9_100 -->. At Ruthven's printed finite rates a product at the chosen purity (Skarstrom's
drier numbers) needs 1.265 <!-- claim: r5_target_coupled --> feed volumes with the other bed supplying the purge,
1.242 <!-- claim: r5_target_clean --> with a clean purge: inside his "one to two times", 0.25 <!-- claim: r5_moved_coupled -->
above the equilibrium boundary.**

- **What the sources print:** Skarstrom's purge arithmetic (the worked R from D and P1/P0, the Fig. 3 partial-pressure
  chain, the nitrogen example) agrees with the printed digits within half a unit of the last printed digit in each of those
  checks. Using the printed primary effluent as the feed throughput and the chosen standard-state conversion, the worked
  drier example gives 65.7 <!-- claim: r1_bed_volumes --> gross adsorbent volumes per on cycle against the preferred
  maximum of "about 15" (column 10). The oxygen example leaves part of its flows unaccounted. The patent states
  a balance and a partial-pressure argument, not equilibrium theory: that Skarstrom's balance is the beta' -> 0 limit is
  the page's reading.
- **Misprints in the source:** Ruthven's eq. 11.8 is inconsistent as printed (the page uses the form that reproduces
  eq. 11.7); Table 11.4 step 2 lacks the adsorption term and gives signs consistent with velocity measured along -z; the
  Fig. 11.21 label and caption disagree on two parameters (the caption is used).
- **Limits of the finding:** (1) Fig. 11.20(a) leaves its basis unspecified. The closed form in moles lies within
  0.020 <!-- claim: r2_overlay_max_dev --> of every digitised point, about the estimated reading error, and the curves
  fall as 1/r at beta' = 0, consistent with a molar basis; Ruthven's rule of thumb is by actual volume. (2) The page
  chooses the pressure history, the pressurisation boundary conditions and the pressure-step dispersion and mass-transfer
  prescriptions (CHOSEN). The finite-rate results use these choices, and the dispersion check concerns the equilibrium
  patch with the stated pressure-step model. (3) Dispersion leaves the interior drift root unchanged when D is uniform in z
  within each step and endpoint contributions are negligible. At Pe = 53 the root moves by
  -6.3e-5 <!-- claim: r3_pe53_shift --> (the first-order extrapolation of the shifts on n = 400, 800, 1600). (4) **V3 holds at Pe = infinity, G9's hypothesis (no dispersion):** far from the boundary the closed-form product purity G9
  is approached at observed order 1.01 <!-- claim: v3_order --> (inside the window fixed before the run) on the three
  finest grids, and the first-order extrapolation is within 1e-7 <!-- claim: v3_extrapolated_gap --> of G9; near the boundary the
  finite-volume cyclic steady state approaches G9 more slowly, so only the verdicts are claimed there. (5) The
  finite-rate target depends on the chosen P(t), D and k prescriptions in the pressure steps; only k is varied (by the k
  break row, across the whole cycle). The first-order extrapolation from the two coarser grids is 1.2608 <!-- claim: r5_target_coupled_n200 --> against the headline value from the two finer ones. Coupling the beds raises the target by
  0.023 <!-- claim: r5_gap_coupled_minus_clean --> relative to a clean purge. (6) Recovery and enrichment (Fig. 11.20b, c) are not
  tested; the equilibrium theory is isothermal, linear and trace, with no pressure drop, and Ruthven reports large deviations from experiment for
  this system.

## Files

`index.py` (paired `index.ipynb`) is the page; `model.py` the bed on pymrm operators; `closed_form.py` the patent arithmetic
and the closed forms of the equilibrium theory; `studies.py` the studies that the claims and the break rows both call;
`test_model.py` fast checks; `data/` the printed numbers, the digitised overlay and the check values, each with a
provenance sidecar.
