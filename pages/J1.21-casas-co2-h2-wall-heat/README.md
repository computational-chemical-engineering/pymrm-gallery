# J1.21: CO2 and H2 on activated carbon: what the metal wall of a lab column adds to the capacity

The page takes the column model of Casas et al. (2012) for CO2 and H2 on activated carbon, holds it against the thermocouples of their 21 runs, and then removes the metal wall.

- **Structures:** `S4`, `S5`, `S7`, `S10` (solid uptake, moving fronts, heat effects, gas flow from the total balance)
- **Reference:** N. Casas, J. Schell, R. Pini and M. Mazzotti, Adsorption 18, 143-161 (2012), doi `10.1007/s10450-012-9389-z` (journal page = PDF page + 142). Second: Casas, Schell, Joss and Mazzotti, Sep. Purif. Technol. 104, 183-192 (2013), doi `10.1016/j.seppur.2012.11.018`. Isotherms: Schell, Casas, Pini and Mazzotti, Adsorption 18, 49-65 (2012), doi `10.1007/s10450-011-9382-y`.
- **Data:** Figs. 4, 7, 9, 10 and 11, DIGITISED from vector graphics (tier 4), Table 5, Fig. 8 of Schell et al.; velocities and scores of the refits, computed offline; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

To size an adsorber, a vessel with a solid that takes one gas out of a mixture, people measure a breakthrough curve in a small steel column: they feed the mixture to a clean bed and record when the gas that should be held appears at the outlet. Casas et al. (2012) did this for CO2 and H2 on activated carbon, in a column of `2.5 cm` whose metal can store far more heat than the carbon. **In their model, with the wall coefficient and the flow fitted to their measured temperatures, the same clean bed without its metal keeps its heat and lets CO2 through after about 0.64 <!-- claim: ratio_ref --> of the time (equal parts CO2 and H2, `15 bar`, `25 °C`); refits that follow the measurements at least as well give between 0.57 <!-- claim: refit_min --> and 0.65 <!-- claim: refit_max -->.** What the lab column holds per kg of carbon depends on its own length and flow, while the bed that keeps its heat holds nearly the same in a longer bed. So for the first pass through a clean bed at feed temperature the time of a wide bed, whose heat does not reach the wall, follows from the loading (the CO2 held per kg) at the temperature behind the front and not from the lab time; the bed of a pressure swing cycle (PSA, loaded at high and cleaned at low pressure) starts warm and partly loaded and needs a cycle model.

This is a model result: no wide bed was measured. That heat shortens breakthrough is textbook knowledge; the size for this column, its test on the 21 runs, the range of the refits and the hand rule are the page's.

- **Against the runs.** One velocity factor for all runs gives arrival times with an rms error of 9.6 <!-- claim: arrival_rms_one --> % and highest temperatures with 4.5 <!-- claim: peak_rms_one --> K; one velocity per run gives 5.0 <!-- claim: arrival_rms_run --> %. The model's highest temperatures are too low in 21 <!-- claim: runs_low_run --> of the 21 runs.
- **The metal is the store.** It can hold 12.3 <!-- claim: wall_over_carbon --> times as much heat per degree as the carbon. A balance of one slice with printed constants meets the last reading at `35 cm` within `3.5 K` in 21 <!-- claim: slice_inside --> of the 21 runs. Insulating the outside changes the time little.
- **What carries over.** The bed without its metal holds 2.14 <!-- claim: q_heat_min --> to 2.25 <!-- claim: q_heat_max --> mol/kg from `1.2` to `5 m` and at one and two times the flow, and 1.97 <!-- claim: q_heat_L1p2_u5 --> mol/kg at five times the flow. The ratio of the times belongs to the lab column: 0.74 <!-- claim: ratio_L1p2_u2 --> at twice the flow, 0.56 <!-- claim: ratio_L5_u1 --> at `5 m`.
- **Hand rule.** Two balances give the time of the bed that keeps its heat 2.5 <!-- claim: hand_late_min --> % to 7.4 <!-- claim: hand_late_max --> % late over the 24 conditions of Table 5, and 14 <!-- claim: hand_late_2pct --> % late for a feed with `2 %` CO2. It leaves out the uptake rate: at five times the flow it is 15 <!-- claim: hand_late_u5 --> % late.
- **Misprints and gaps in the papers.**
  - 2012, Table 4 (p. 152) prints the unit mol/m³ for the saturation loading beside mol/kg for its prefactor; Schell et al. print the same numbers in mmol/g, and mol/kg is used here.
  - 2012, Table 2 (p. 150) prints J/(K m³) for the molar heat capacity of the gases and gives no values; the page's values are CHOSEN.
  - 2013, p. 185 gives `Ri = 2.5 cm` for the lab column; `2.5 cm` is its inner diameter (2012, p. 145).
  - The printed Nusselt expression, with the axial conductivity as defined in the text, gives 4937 <!-- claim: hL_printed --> W/(m² K), and no reading tried gives the value that the drawn temperatures need. The page fits the coefficient.
  - Figs. 10 and 11 draw some pressures up to `2 bar` from those named in Table 5. With the pressures as drawn the nine CO2 times with equal parts come back within 3.2 <!-- claim: fig11_worst_drawn --> %, with those named within 5.1 <!-- claim: fig11_worst_named --> %.
- **Limits.** One temperature over the radius, constant pressure, ideal gas. The pure H2 per pass stays 2 <!-- claim: fig11_H2_low --> % to 10 <!-- claim: fig11_H2_high --> % short of Fig. 11. No cycle, no water, no other adsorbent.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the column in pymrm, the front theory, the hand rule, the slice balance, the scores against the runs, and two functions for reuse), `test_model.py`, `data/` (digitised figures, Table 5, the refits and the check values, each with a provenance sidecar).
