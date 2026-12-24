# J1.18: CO on activated carbon for hydrogen purification: a printed isotherm row against its own measurements, and in a bed

Lopes et al. (2009) measured the isotherms of five gases on the activated carbon AC5-KS and printed the constants of a Virial fit; Lopes, Grande and Rodrigues (2011) print the same constants and use the Virial model for breakthrough curves and pressure swing cycles that purify hydrogen. The page compares the CO row with the CO points of the first paper, shows which changes of the row follow them, and puts both forms of the row in an isothermal bed.

- **Structures:** `S4` (transient column), `S5` (sharp fronts), `S7` (gas and adsorbed phase in one system)
- **References:** F. V. S. Lopes, C. A. Grande, A. M. Ribeiro, E. L. G. Oliveira, J. M. Loureiro and A. E. Rodrigues, Ind. Eng. Chem. Res. 48, 3978-3990 (2009), doi `10.1021/ie801132t` (journal page = PDF page + 3977); F. V. S. Lopes, C. A. Grande and A. E. Rodrigues, Chem. Eng. Sci. 66, 303-317 (2011), doi `10.1016/j.ces.2010.10.034` (journal page = PDF page + 302)
- **Data:** pure isotherms, the CO and CO₂ outlets and the thermocouple peaks of run 4, the loadings and the gas temperature at the bed inlet, all DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

An isotherm equation turns the pressure of a gas into the amount that a carbon adsorbs, and a column model takes its constants from a table in a paper. Lopes et al. (2009) measured the uptake of carbon monoxide on the activated carbon AC5-KS and printed a row of constants for it; a paper of 2011 prints the same row. **The printed row does not give back the measured points: at `7 bar` and `303 K` it has either no solution or more than 5.3 <!-- claim: henry_7bar --> mol/kg, whatever surface area is put in the equation, where 2.04 <!-- claim: read_q7 --> mol/kg was measured.** With the carbon's own surface area, reversing the sign of one constant brings the row within about 5 % <!-- claim: rev_worst --> of the points above `0.9 bar`, but a change of another constant does nearly as well, so the points do not say which one to change. In a bed at equilibrium with a feed of `4 %` CO and `26 %` CO₂ in hydrogen (the 2011 paper's run 4, at `5 bar` and `323 K`) the printed row holds 4.2 <!-- claim: held_ratio --> times as much CO as the row with that sign reversed, so plot a row over its own data before it goes into a column model.

- **Why no surface area helps.** Both interaction coefficients of the printed row are negative, so its loadings lie above the low-pressure straight line (the Henry line), which is 2.65 <!-- claim: henry_ratio_last_303 --> times the measurement at the last point at `303 K`.
- **In a pressure swing cycle.** The 2011 paper simulates a cycle fed at `10 bar`; its Fig. 10a draws the gas at the bed inlet at 309.4 <!-- claim: fig8_T_drawn --> K. At that temperature the printed row, with the carbon's own area, has no loading for this feed above 9.3 <!-- claim: fig8_last_p_drawn --> bar. This tests the row, not which constants the simulation used.
- **In run 4.** At equilibrium with the feed the printed row holds 54.6 <!-- claim: held_printed --> mmol CO at `323 K`, the reversed one 13.0 <!-- claim: held_rev -->; at `328 K` the factor is 3.4 <!-- claim: held_ratio_328 -->. The measured outlet curve leaves 7 <!-- claim: meas_held_scaled --> to 11 <!-- claim: meas_held_read --> mmol at `1214 s`, a few kelvin warmer. The page's column, without heat balance, does not predict run 4.
- **Limits.** The points near `0.18 bar` do not test the CO row: the other gases' rows miss their lowest points by 2.6 <!-- claim: low_ctrl_min --> to 22.6 <!-- claim: low_ctrl_max --> %. Why the CO row and the CO points differ is not known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the Virial isotherm, the solvers that stop at a pressure maximum, two-front theory, the pymrm column, the studies behind the claims and `screen_row` for other rows), `test_model.py`, `data/` (digitised points and the check values, each with a provenance sidecar).
