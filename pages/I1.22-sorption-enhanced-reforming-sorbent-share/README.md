# I1.22: Ding and Alpay (2000): more catalyst, not more sorbent, for more hydrogen per CO2 held

Ding and Alpay (2000) mixed a steam reforming catalyst with a sorbent, a solid that takes up CO2, and measured and calculated how much more methane converts while the sorbent fills. The page rebuilds their model of the bed in pymrm and keeps the account in moles: which part of the CO2 held stands for extra methane, and what changes that part.

- **Structures:** `S4` (transient bed), `S7` (gas and sorbent load in one Newton system), `S10` (total flux as an algebraic unknown)
- **Reference:** Y. Ding and E. Alpay, Chem. Eng. Sci. 55, 3929-3940 (2000), doi `10.1016/s0009-2509(99)00597-7`, with its companion on the sorbent, Chem. Eng. Sci. 55, 3461-3474, doi `10.1016/s0009-2509(99)00596-5`. Kinetics: Xu and Froment (1989), from page `C2.1`. Sheikh, Kershenbaum and Alpay (1998), Chem. Eng. Sci. 53, 2933-2939, cited in the paper for criteria on catalyst and sorbent combinations, was not read.
- **Data:** Figs. 2 to 9, DIGITISED (tier 4); Figs. 4 and 5 lines are the authors' calculated curves. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In sorption-enhanced reforming a solid takes up CO2 so that more methane turns into hydrogen, but it also takes up the CO2 that the reformer would have made without it. In a model of the bed of Ding and Alpay (2000) at `450 °C` with six steam per methane, filled once from clean sorbent, only 13 % <!-- claim: n2_share_min --> to 34 % <!-- claim: n2_share_max --> of the CO2 taken up stands for extra methane; the range covers catalyst mass and activity, wall heat transfer and uptake rate, which the paper does not settle. Twice the sorbent gives about twice the extra hydrogen and leaves this share the same within `4 %`, while twice the catalyst raises it by 13 % <!-- claim: n4_catalyst_change --> or more. With an infinitely fast catalyst at constant temperature the share stops at 56 % <!-- claim: n5_limit -->, because the last methane converts only at CO2 pressures where the sorbent holds little.**

- **Ends.** The shares are for a bed filled to the end. Stopped when the outlet carries `5 %` of its final CO2 flow they are 0.189 <!-- claim: n2_share5_min --> to 0.394 <!-- claim: n2_share5_max -->, with the same ranking of catalyst and sorbent.
- **Conditions.** The sorbent leaves the share alone when uptake is fast against the filling time; at an uptake constant of `0.01 1/s` it does not. The range does not span the choice of rate law and equilibrium constants. For the paper's other feeds the catalyst's gain can be smaller than for six steam per methane.
- **Limit.** For the feeds of the paper it runs from 0.552 <!-- claim: n5_limit_feeds_min --> to 0.609 <!-- claim: n5_limit_feeds_max -->; with the same isotherm at `600 °C` it would be 0.284 <!-- claim: n5_limit_600C -->.
- **The measured run.** The one run with both curves (Figs. 2 and 3) gives 0.19 <!-- claim: meas_shift_10s --> to 0.51 <!-- claim: meas_fig2_all -->, depending on the clock between its two figures. It contains the calculated values and does not choose among them.
- **The published curves.** With the constants as printed the model does not return the authors' calculated temperatures of Fig. 5 (rms 35.9 <!-- claim: fig5_rms_printed_without --> K without uptake). A heat balance over the figure's own curve, without kinetics, needs a wall coefficient of 7.8 <!-- claim: n7_wall_min --> to 15.1 <!-- claim: n7_wall_max --> W/(m² K); Eqs. 10 and 11 give about ten times the lower value. The paper does not print the value it used, and no reason for the difference was found. The page carries both.
- **Conflicts and misprints in the paper.**
  - Catalyst: Table 2 (p. 3933) gives `139.0 kg/m³`, which is `3.87 g` in the tube; the text (p. 3931) says about `7.2 g`.
  - Eq. 8 (p. 3933) has a plus sign before the reaction term; with the heats of Eqs. 1 to 3 that heats the bed, which Fig. 5 shows cooled.
  - Page 3932 prints a hydrogen rate with 3(R_I + R_III) + (R_II + R_III); the stoichiometry of Eqs. 1 to 3 gives 3 R_I + 4 R_II + R_III.
- **Limits of the page.** One filling of clean sorbent: no regeneration, no cycles, no radial profile. The beds with and without uptake have equal heat capacity (CHOSEN).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the batch of beds in pymrm, the account, the limit, `bed_share` for reuse), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
