# J1.11: Skarstrom's purge rule, where equilibrium theory puts the boundary of a PSA cycle

Skarstrom's 1960 patent (US 2,944,627) sizes the purge of a heatless air drier with one balance, R = (R + D)/(P1/P0)
(column 9), equating the actual volume of low-pressure purge with that of the high-pressure total primary effluent, which the trace model identifies with feed-step throughput.
Ruthven (1984, section 11.3) prints the equilibrium theory of the same four-step cycle (eqs. 11.5 to 11.9) and its
critical purge to feed ratio only as curves (Fig. 11.20a), a rule of thumb ("between one and two times the volume of the
feed stream", p. 362) and a parameter set for CO2 in helium on silica gel (Table 11.5). This page derives the boundary
in closed form from Ruthven's equations, finds it again as an extrapolated root of the one-cycle patch drift in pymrm, and
computes the product at finite rates with and without adsorption while the pressure changes.

- **Structures:** `S4` (the transient bed through a four-step cycle) and `S7` (gas and adsorbed phases coupled by a linear
  driving force in an `(n, 2)` layout, and two beds coupled through the purge)
- **References:** C. W. Skarstrom, US Patent 2,944,627 (1960), read from the page images; D. M. Ruthven, *Principles of
  Adsorption and Adsorption Processes*, Wiley 1984, section 11.3, pp. 361 to 368, read from the page images. The four
  originals Ruthven cites (Shendalman and Mitchell 1972, Chan, Hill and Wong 1981, Mitchell and Shendalman 1973, Raghavan,
  Hassan and Ruthven 1984) are cited, not consulted. No PDF and no page image is stored in the repository.
- **Data:** printed strings from Ruthven's Table 11.5, the Fig. 11.21 caption, the Fig. 11.22 legend and the patent's
  worked examples; independent check values of a second route; and digitised Fig. 11.20(a) points for the overlay and its
  deviation comparisons. The patent prints no isotherm, so none of its figures is rebuilt.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Skarstrom's 1960 rule for a heatless drier, a purge volume at the low pressure equal to the gas volume that passed
the bed at the high pressure, is the least purge that keeps a bed clean when gas and adsorbent are in equilibrium, in
the limit of a trace component that is almost wholly adsorbed. With a linear isotherm, a carrier that is not adsorbed
and a bed long enough to keep the feed front, this least purge is (P_H/P_L)^beta' feed volumes, beta' being the share
of the component that is in the gas: 1.015 <!-- claim: r2_gcrit_co2 --> for the CO2 in helium on silica gel of Ruthven's 1984 textbook, where Skarstrom's
equality leaves 0.5 % <!-- claim: r4_G9_100 --> of the feed concentration in the product. At Ruthven's finite rates
the purge needed depends on what the model assumes while the pressure changes. If adsorption continues during the
pressure steps, 1.27 <!-- claim: r5_target_coupled --> feed volumes give a product with 1 part in 4000 of the feed
concentration; if the adsorbed phase stays unchanged in both, 2 feed volumes still leave more than
four <!-- claim: r5_noexchange_over_target --> times that. Ruthven's Table 11.4 prints this for the blowdown; it prints no
balance for the pressurisation, the step that decides.**

Chan, Hill and Wong derived the critical purge to feed ratio in 1981 (Ruthven, p. 363; their paper was not read for
this page). Ruthven reprints their curves without the formula, and this page derives it again from his equations.

- **The boundary:** gamma_c = (P_H/P_L)^beta' by actual volume (CHOSEN) is 1.0150 <!-- claim: r2_gcrit_co2 -->
  (1.0145 <!-- claim: r2_gcrit_co2_lo --> to 1.0156 <!-- claim: r2_gcrit_co2_hi --> over the printed digits of Table 11.5) for
  Ruthven's CO2 system, 1.0001 <!-- claim: r2_gcrit_air --> for his air drier (the balance is short by
  0.00012 <!-- claim: r2_excess_air --> there), and 1.688 <!-- claim: r2_weak --> for a chosen weakly adsorbed case, where
  Skarstrom's rule supplies 59 % <!-- claim: r2_share --> of it. That is the purge for zero drift; it holds for a bed long
  enough to keep the feed front, which the weak case with the feed step of Table 11.5 is not. A pymrm solution finds the
  boundary as the extrapolated root of the one-cycle drift: for the CO2 case it is within
  1e-8 <!-- claim: r3_root_gap_to_closed_form --> of the closed form and at least 0.01 <!-- claim: r3_root_above_skarstrom -->
  above 1 (with the pressure steps frozen it extrapolates to 1 to the displayed precision on the shortened ladder).
- **Around the boundary** (cyclic steady state, equilibrium CO2 case, Pe = infinity): a tenth more purge leaves a relative
  product concentration below 1e-4 <!-- claim: r4_phi_110_max --> on the tested grids. A tenth less leaves
  6.1 % <!-- claim: r4_G9_090 --> of the feed concentration in the product and Skarstrom's equality
  0.54 % <!-- claim: r4_G9_100 --> (closed form).
- **Finite rates, adsorption in all four steps** (the page's choice; Ruthven's printed k and Pe): a product with 1 part in
  4000 of the feed concentration (Skarstrom's drier numbers) needs 1.27 <!-- claim: r5_target_coupled --> feed volumes with the
  other bed supplying the purge and 1.24 <!-- claim: r5_target_clean --> with a clean purge,
  0.25 <!-- claim: r5_moved_coupled --> above the equilibrium boundary (coupled).
- **Finite rates, no adsorption in the pressure steps:** at cyclic steady state the product holds
  9.8e-3 <!-- claim: r5_noexchange_phi_127 -->, 3.4e-3 <!-- claim: r5_noexchange_phi_150 --> and
  1.15e-3 <!-- claim: r5_noexchange_phi_200 --> of the feed concentration at 1.27, 1.5 and 2 feed volumes, so the target is not
  reached between one and two volumes. With the adsorption left out of the blowdown only, it is reached before 1.5 volumes: the
  pressurisation decides. Ruthven's Fig. 11.22 follows the product of this case (Pe = 1000, k = 0.0467, alpha = 1.5) over 16
  half cycles. Read by eye it is 0.10 at half cycle 8 and 0.04 at half cycle 16, each with an error of 0.01. The start-up
  without adsorption in the pressure steps gives 0.106 <!-- claim: r5_startup_noexchange_hc8 --> and
  0.036 <!-- claim: r5_startup_noexchange_hc16 -->, with adsorption in all steps 0.072 <!-- claim: r5_startup_exchange_hc8 -->
  and 0.012 <!-- claim: r5_startup_exchange_hc16 -->. That the ordinate is the end of the feed step and that the beds start
  saturated are inferred.

- **What the sources print:** Skarstrom's purge arithmetic (the worked R from D and P1/P0, the Fig. 3 partial-pressure
  chain, the nitrogen example) agrees with the printed digits within half a unit of the last printed digit in each of those
  checks. Using the printed primary effluent as the feed throughput and the chosen standard-state conversion, the worked
  drier example gives 65.7 <!-- claim: r1_bed_volumes --> gross adsorbent volumes per on cycle against the preferred
  maximum of "about 15" (column 10). Column 12 calls the balance the minimum purge: with somewhat less, the product keeps
  "a given percentage" of the feed's water. The oxygen example leaves part of its flows unaccounted. The patent states
  a balance and a partial-pressure argument, not equilibrium theory: that Skarstrom's balance is the beta' -> 0 limit is
  the page's reading.
- **Misprints in the source:** Ruthven's eq. 11.8 is inconsistent as printed (the page uses the form that reproduces
  eq. 11.7); the Fig. 11.21 label and caption disagree on two parameters (the caption is used).
- **Where the page differs from the source:** Table 11.4 has no adsorption term in the pressure step it writes out (step 2, the blowdown), so
  there the adsorbed phase stays as it is while the pressure changes; it gives no separate balance for pressurisation. The page
  lets the adsorbed phase exchange in both pressure steps, as equilibrium theory does, and gives the results without exchange
  beside it. With velocity along +z the signs of step 2 change.
- **Limits of the finding:** (1) Fig. 11.20(a) leaves its basis unspecified. The closed form in moles lies within
  0.020 <!-- claim: r2_overlay_max_dev --> of every digitised point, about the estimated reading error, and the curves
  fall as 1/r at beta' = 0, consistent with a molar basis; Ruthven's rule of thumb is by actual volume. (2) The page
  chooses the pressure history, the pressurisation boundary conditions and the pressure-step dispersion and mass-transfer
  prescriptions (CHOSEN). The finite-rate results use these choices, and the dispersion check concerns the equilibrium
  patch with the stated pressure-step model. (3) Dispersion leaves the interior drift root unchanged when D is uniform in z
  within each step and endpoint contributions are negligible. At Pe = 53 the root moves by
  -6.3e-5 <!-- claim: r3_pe53_shift --> (the first-order extrapolation of the shifts on n = 400, 800, 1600). (4) **The closed form G9 is checked at Pe = infinity, its hypothesis (no dispersion):** far from the boundary the closed-form product purity G9
  is approached at observed order 1.01 <!-- claim: v3_order --> (inside the window fixed before the run) on the three
  finest grids, and the first-order extrapolation is within 1e-7 <!-- claim: v3_extrapolated_gap --> of G9; near the boundary the
  finite-volume cyclic steady state approaches G9 more slowly, so only the verdicts are claimed there. (5) The
  finite-rate target depends on the chosen P(t), D and k prescriptions in the pressure steps, above all on whether adsorption
  continues in them (see above); k is varied by the k break row, across the whole cycle. P(t) and D in the pressure steps are not
  varied. The first-order extrapolation of the target from the two coarser grids is
  1.2608 <!-- claim: r5_target_coupled_n200 --> against the value above from the two finer ones. Coupling the beds raises the target by
  0.023 <!-- claim: r5_gap_coupled_minus_clean --> relative to a clean purge. (6) Recovery and enrichment (Fig. 11.20b, c) are not
  tested; the equilibrium theory is isothermal, linear and trace, with no pressure drop, and Ruthven reports large deviations from experiment for
  this system.

## Files

`index.py` (paired `index.ipynb`) is the page; `model.py` the bed on pymrm operators; `closed_form.py` the patent arithmetic
and the closed forms of the equilibrium theory; `studies.py` the studies that the claims and the break rows both call;
`test_model.py` fast checks; `data/` the printed numbers, the digitised overlay and the check values, each with a
provenance sidecar.

## Corrections

- 2026-12-23: the page said that at Ruthven's printed finite rates a 1-in-4000 product needs a purge inside his "between one and
  two times". That holds for the page's own model, in which adsorption continues during the pressure steps. Without adsorption
  in either of them the product at 2 feed volumes still holds more than four times that concentration. Table 11.4 prints the
  blowdown that way and has no balance for the pressurisation.
- 2026-12-23: the missing adsorption term in step 2 of Table 11.4 was listed as a misprint. As printed, the adsorbed
  phase does not change while the pressure does, and the curve of Fig. 11.22 agrees with that at the two points read.
- 2026-12-23: the first Reuse item said that changing `P` sizes the purge of another linear trace bed. `thetaF` has to change with
  `tstar`, the bed has to hold the feed front, the carrier must not adsorb, and `target` needs a bracket for the new case.
