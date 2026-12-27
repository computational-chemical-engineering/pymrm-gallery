# I1.22: After Ding and Alpay (2000): catalyst, not sorbent, raises the extra hydrogen per CO2 held in sorption-enhanced reforming

Ding and Alpay (2000) mixed a steam reforming catalyst with a sorbent, a solid that takes up CO2, and measured and calculated how much more methane converts while the sorbent fills. The page rebuilds their model of the bed in pymrm and keeps the account in moles: which part of the CO2 held stands for extra methane, and what changes that part.

- **Structures:** `S4` (transient bed), `S7` (gas and sorbent load in one Newton system), `S10` (total flux as an algebraic unknown)
- **Reference:** Y. Ding and E. Alpay, Chem. Eng. Sci. 55, 3929-3940 (2000), doi `10.1016/s0009-2509(99)00597-7`, with its companion on the sorbent, Chem. Eng. Sci. 55, 3461-3474, doi `10.1016/s0009-2509(99)00596-5`. Kinetics: Xu and Froment (1989), from page `C2.1`. Sheikh, Kershenbaum and Alpay (1998), "Analytical basis for separation enhanced reaction in continuous flow processes", Chem. Eng. Sci. 53(16), 2933-2939, doi `10.1016/s0009-2509(98)00113-4`, cited in the paper for criteria on catalyst and sorbent combinations, treats a well-mixed reactor in steady flow and gives the enhancement of the conversion, not the share that this page computes.
- **Data:** Figs. 2 to 9, DIGITISED (tier 4); Figs. 4 and 5 lines are the authors' calculated curves. Independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

In sorption-enhanced reforming a solid, the sorbent, takes up CO2 so that more methane turns into hydrogen. **In a model of the bed of Ding and Alpay (2000) at `450 °C` with six steam per methane, 13 % <!-- claim: n2_share_min --> to 34 % <!-- claim: n2_share_max --> of the CO2 taken up in one filling of clean sorbent stands for extra methane; the rest would have been made without the sorbent too.** The range covers the catalyst activity, the wall heat transfer and the uptake rate, which the paper does not settle, and the comparison is with a bed of the same heat capacity without uptake. Twice the catalyst raises this share by at least 13 % <!-- claim: n4_catalyst_change --> of its value, twice the sorbent in the same tube changes it by less than `4 %`, and sorbent put in place of catalyst lowers it. With infinitely fast reaction and uptake at constant temperature the share would be 56 % <!-- claim: n5_limit -->. The paper's measured runs scatter around this model: for the same feed 11 <!-- claim: n12_above_clear --> of 17 <!-- claim: n12_runs --> give a clearly larger share and 4 <!-- claim: n12_below_clear --> a clearly smaller one; the page does not settle why.

Clearly means by more than the reading error of Figs. 6 to 9, where the share also changes more with steam ratio and pressure than in the model. The measured curves give 0.19 <!-- claim: n12_meas_min --> to 0.62 <!-- claim: n12_meas_max -->; the run with a CO2 curve (Figs. 2 and 3) gives 0.19 <!-- claim: meas_shift_10s --> to 0.51 <!-- claim: meas_fig2_all -->, depending on its clocks.

- **Conditions.** The sorbent leaves the share alone when uptake is fast, not at `0.01 1/s`. For other feeds twice the catalyst gains as little as 6 % <!-- claim: n4_far_catalyst_change -->. Twice the sorbent in a longer tube with the same catalyst raises the share by 3 % <!-- claim: n9_long_min --> to 9 % <!-- claim: n9_long_max -->, because the wall area grows too.
- **Comparison bed.** Against a bed with catalyst only (Table 2) or with silicon carbide (the experiment) the share would be 0.05 <!-- claim: n13_unequal_min --> to 0.43 <!-- claim: n13_unequal_max -->, because such beds cool at another speed. The authors' calculated Fig. 5 goes with equal beds.
- **Published curves.** With the wall coefficient of Eqs. 10 and 11, 102 <!-- claim: n7_wall_printed --> W/(m² K), this page's model does not return the calculated temperatures of Fig. 5 (rms 35.9 <!-- claim: fig5_rms_printed_without --> K without uptake). A heat balance over that figure needs 7.8 <!-- claim: n7_wall_min --> to 15.1 <!-- claim: n7_wall_max --> W/(m² K). The paper prints no value; no reason for the difference was found.
- **Limits of the page.** One filling, no cycles, no radial profile.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the batch of beds in pymrm, the account, the limit, `bed_share` for reuse), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
