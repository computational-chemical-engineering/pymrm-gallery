# J3.8: Achenbach (1994): a planar solid oxide fuel cell with internal reforming in cross-, co- and counter-flow

Achenbach (1994) simulates an adiabatic planar solid oxide fuel cell with methane reforming in the fuel channel and compares three arrangements of the fuel and air streams. The paper prints its rate laws and a table of results, but not its ohmic resistance, heat transfer coefficients or in-plane conduction. The page reads the ohmic law off the paper's cross-flow maps, sets one conduction number on the cross-flow row, computes the co- and counter-flow rows, and scans the inputs that are not printed.

- **Structures:** `S6` (the cell plane), `S7` (fuel, air and solid temperatures), `S10` (one voltage, shift equilibrium)
- **Reference:** E. Achenbach, J. Power Sources 49, 333-348 (1994), doi `10.1016/0378-7753(93)01833-4` (journal page = PDF page + 332). Rechenauer and Achenbach (1993) is cited by the paper, not consulted. The ohmic law, the area factor of the reforming rate and the rebuilt cell are the page's own.
- **Data:** Tables 1 and 2 as printed; contour crossings of Figs. 2 and 3, DIGITISED (tier 6: the paper's own simulation, not measurements); independent check values; the NIST Shomate rows of page `D3.8`. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Under Eqs. 9 to 17 the cross-flow maps imply one ohmic resistance curve, 0.2429 <!-- claim: c5_Ro --> ohm cm2 at `1000 °C` with 44.50 <!-- claim: c5_Eo --> kJ/mol. With it, the rebuilt cell deviates from the printed voltages by -2.3 <!-- claim: c8_co --> mV in co-flow and 0.3 <!-- claim: c8_counter --> mV in counter-flow, and from the printed current spreads by -8.5 <!-- claim: c10_co --> % and 1.0 <!-- claim: c10_counter --> %. No number of those two rows is used, but they were known while the unprinted inputs were chosen. In all `14` cases of the scan the voltage order is counter-, cross-, co-flow and co-flow has the most even current. The close agreement does depend on the choices: 4 <!-- claim: s_inside --> of the `14` cases keep every deviation inside the page's windows (`5 mV`, `5 °C`, `10 %`), and the co-flow voltage deviates by -7.7 <!-- claim: s_co_U_min --> to 9.3 <!-- claim: s_co_U_max --> mV over the scan.**

- **What limits the agreement.** A constant ohmic resistance of 0.2777 <!-- claim: k_Ro --> ohm cm2, set on the cross-flow voltage, fits the co- and counter-flow isotherms better than the read law: 1.2 <!-- claim: k_iso_co --> and 4.4 <!-- claim: k_iso_counter --> °C rms, against 6.1 <!-- claim: c12_co --> and 5.5 <!-- claim: c12_counter --> °C. It misses the counter-flow voltage by -7.0 <!-- claim: k_counter_U --> mV and its current spread by -17 <!-- claim: k_counter_dj --> %.
- **Why the voltages differ.** With the exponentials of all three resistances frozen at `1000 °C` (the factor T of Eqs. 9 to 11 stays), the three voltages of the rebuilt cell lie within 1.3 <!-- claim: c15_spread --> mV. Isothermal cells at the two mean temperatures give 0.67 <!-- claim: c16_share --> of the gain of counter- over co-flow.
- **Gradients.** The co-flow gradient, `5.08` °C/mm in Table 2 (p. 342), is 2.02 <!-- claim: v_co_grad --> in the rebuilt cell and 2.20 <!-- claim: c11_map --> on Fig. 3(c). The counter-flow gradient, printed as `5.13`, is 6.59 <!-- claim: v_counter_grad --> in the rebuilt cell.
- **Misprints and conflicts in the paper.**
  - Eq. 4 (p. 335) prints H2O where H2 is needed as the fuel of the first overall reaction; Eq. 20 (p. 337) has no temperature in its oxygen term; Eq. 21 (p. 337) lacks a plus sign before its last conduction term.
  - Table 1 (p. 340): the air outlet of `10.64 mol/h` is 0.050 <!-- claim: c2_faraday_gap --> mol/h from the value that follows from the current, and equals the value for complete oxidation of the fuel within its rounding.
  - The cross-flow air outlet of `1003 °C` (Table 2; `1276 K` in Table 1) does not close the adiabatic balance of the printed streams, which needs 1008.3 <!-- claim: c3_cross_closing --> °C. The co- and counter-flow rows close.
  - The text (p. 339) has methane "completely converted in the first 15 mm"; on Fig. 2(a) a fraction of 0.096 <!-- claim: c7_left_map --> of the inlet flux is left there on the lower of the two lines read.
- **What the paper does not print, read or scored.** Eq. 12 follows Fig. 2(a) when it acts on 0.532 <!-- claim: c6_fr_y86 --> and 0.534 <!-- claim: c6_fr_y96 --> of the active area on two lines. This reading assumes a `3 °C` fall before the first drawn isotherm; `0` or `10 °C` changes the factor by 0.003 <!-- claim: c6_edge -->.
- **Limits.** Heat transfer coefficients, in-plane conduction and the reading steps are CHOSEN. All reference data are the paper's own simulation. Stack ends, load changes and gas recycling are not treated.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (thermodynamics, rate laws, the finite-volume cell solved by `pymrm.newton`, the `solve_bvp` route and the map readings), `studies.py` (the studies behind the claims, called again for the break table), `test_model.py`, `data/` (printed tables, digitised contours and check values, each with a provenance sidecar).
