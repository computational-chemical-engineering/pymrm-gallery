# J1.21: CO2 and H2 on activated carbon: what the metal of a lab column adds to the capacity

The page takes the column model of Casas et al. (2012) for CO2 and H2 on activated carbon, holds it against the thermocouples of the 21 runs whose temperatures are drawn, and then removes the metal.

- **Structures:** `S4`, `S5`, `S7`, `S10` (solid uptake, moving fronts, heat effects, gas flow from the total balance)
- **Reference:** N. Casas, J. Schell, R. Pini and M. Mazzotti, Adsorption 18, 143-161 (2012), doi `10.1007/s10450-012-9389-z` (journal page = PDF page + 142). Second: Casas, Schell, Joss and Mazzotti, Sep. Purif. Technol. 104, 183-192 (2013), doi `10.1016/j.seppur.2012.11.018`. Isotherms: Schell, Casas, Pini and Mazzotti, Adsorption 18, 49-65 (2012), doi `10.1007/s10450-011-9382-y`.
- **Data:** Figs. 4, 7, 9, 10 and 11, DIGITISED from vector graphics (tier 4), Table 5, Fig. 8 of Schell et al.; velocities and scores of the refits, computed offline; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

To size an adsorber, a vessel with a solid that takes one gas out of a mixture, people feed the mixture to a small clean column and record when that gas appears at the outlet. Casas et al. (2012) did this for CO2 and H2 on activated carbon in a column of `2.5 cm` whose metal, tube and heating jacket together, can store far more heat than the carbon. **In their column model, with the wall coefficient and the flow fitted by this page to the measured temperatures of one run, the same clean bed without its metal keeps its heat and lets CO2 through after about 0.64 <!-- claim: ratio_ref --> of the time (equal parts CO2 and H2, `15 bar`, `25 °C`); refits with other constants that follow all 21 runs no worse by the page's score (arrival times, highest readings and cooling together) gave between 0.52 <!-- claim: refit_min --> and 0.70 <!-- claim: refit_max -->, which is what was tried and not an error margin.** The ratio belongs to this column: a longer bed, another flow or less metal changes it. For the first pass through a wide clean bed at feed temperature use the CO2 held per kg in the bed that keeps its heat: in the model it changes by less than 5 <!-- claim: q_heat_length_other --> % from `1.2` to `5 m` (25 to 75 % CO2, `15 bar`, `25 °C`) at the gas velocity of the lab column, and it is lower in a shorter or faster bed. No wide bed was measured, and the bed of a pressure swing cycle starts warm and partly loaded and needs a cycle model.

Setting the heat transfer to the wall to zero after a fit on the lab column is the authors' own route (2013, p. 186). The page adds the size of the effect for this column, a score of the lab column model against the 21 runs, the refits and a hand rule.

- **Against the runs.** With one velocity factor the computed arrival times have an rms error of 9.6 <!-- claim: arrival_rms_one --> %. The highest temperatures, as a mean over the five thermocouples, are 4 <!-- claim: peak_low_one --> K too low on average.
- **The metal is the store.** It can hold 12.3 <!-- claim: wall_over_carbon --> times as much heat per degree as the carbon. Insulating the outside changes the time little.
- **Hand rule.** Two balances give the time of the bed that keeps its heat. It comes out 2.5 <!-- claim: hand_late_min --> to 7.4 <!-- claim: hand_late_max --> % late over 24 conditions (25 to 75 % CO2) at the length and flow of the lab column, and 15 <!-- claim: hand_late_u5 --> % late at five times the flow, so do not run up to that time.
- **Limits.** One temperature over the radius, constant pressure and ideal gas are assumed.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the column in pymrm, the front theory, the hand rule, the slice balance, the scores against the runs, and two functions for reuse), `test_model.py`, `data/` (digitised figures, Table 5, the refits and the check values, each with a provenance sidecar).
