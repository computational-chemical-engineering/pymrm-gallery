# J3.21: Tang, Bao and Skyllas-Kazacos (2011): where vanadium crossover leaves the capacity of a flow battery

Tang, Bao and Skyllas-Kazacos (2011) put measured diffusion coefficients of the four vanadium ions into a mixed-tank model of a vanadium flow battery and cycle it 200 times between two voltage limits. The page rebuilds the model from the printed equations, meets the seven end capacities printed in the figures, and follows the three membranes to where the model ends.

- **Structures:** `S1` (balances of well-mixed tanks)
- **Reference:** A. Tang, J. Bao and M. Skyllas-Kazacos, J. Power Sources 196, 10737-10747 (2011), doi `10.1016/j.jpowsour.2011.09.003`. Knehr et al. (2012), J. Electrochem. Soc. 159, A1446-A1459, doi `10.1149/2.017209jes`, and Neyhouse et al. (2022), J. Electrochem. Soc. 169, 090503, doi `10.1149/1945-7111/ac86aa`, were read for the quoted statements only.
- **Data:** the paper's own simulated curves, DIGITISED from vector graphics (tier 6), no measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A vanadium flow battery loses capacity when vanadium ions leak through its membrane (crossover) and pile up in one of the two tanks.
**In the leak model of Tang, Bao and Skyllas-Kazacos (2011) the membrane that leaks least, Selemion AMV, fades slowest at first and ends worst: started from equal tanks and followed past the paper's `200` cycles, its capacity runs down towards zero, while the two leakier membranes settle, near 85 <!-- claim: level_CMV --> % of the first cycle for Selemion CMV and near 89 <!-- claim: level_N115 --> % for Nafion 115.**
The paper itself reports AMV as the slowest at first and the lowest at cycle `200` (pp. 10741, 10742); where each cell ends is worked out here.
The reason lies in the ratios of the four leak coefficients of AMV, not in their size: its negative tank loses vanadium at every state of charge, at any current and voltage limits, so the loss goes on until the capacity is zero. The model has diffusion only, no side reactions and one set of measured coefficients; in a real cell the current, the water and the flow also carry vanadium and can turn the direction of the loss, so this is no advice on which membrane to choose.

**Remixing** is here a return to the start state; the charge that separates the electrolyte again is not counted. At 60 mA/cm² and `1.7/1.1 V` the model stays at or above `95 %` up to cycle 66 <!-- claim: last_95_AMV --> for AMV, 42 <!-- claim: last_95_N115 --> for Nafion 115 and 29 <!-- claim: last_95_CMV --> for CMV. Do not choose a membrane by this order: at `90 %` Nafion 115 comes first (143 <!-- claim: last_90_N115 -->, against 113 <!-- claim: last_90_AMV --> for AMV and 66 <!-- claim: last_90_CMV --> for CMV). At 20 mA/cm² and `95 %` the counts are 15 <!-- claim: last_low_95_AMV --> for AMV, 8 <!-- claim: last_low_95_N115 --> for Nafion 115 and 6 <!-- claim: last_low_95_CMV --> for CMV, and with random errors of `10 %` in the coefficients AMV has the largest count at `95 %` in only about half <!-- claim: err10_amv_first_95 --> of the draws.

- **Reached in the model, with numbers.** The Selemion AMV cell is at 37 <!-- claim: amv_kept_1000 --> % of its first cycle after `1000` cycles and at zero after about 664 <!-- claim: amv_zero_h --> h of cycling.
- **Condition, derived on the page.** For equal tanks, `k2 < 3 k4` is enough for a loss from the negative tank to stop above zero, and `k5 < 3 k3` for a loss from the positive tank. The reverse needs nearly full charge and discharge; the page shows a counterexample, and two sets with a positive fraction but no level. Unequal volumes are not covered.
- **Not in the model.** Water transfer, migration and convection, which can turn the direction of the net transfer (Knehr et al.). The paper itself notes that its model, with side reactions, collects the vanadium of Nafion 115 in the negative tank, where a kilowatt-scale test with Nafion 115 collected it in the positive tank (pp. 10744, 10745; the test used a low range of state of charge). The page says nothing on how a real cell with AMV ends.
- **Coefficients.** Random errors of `10 %` in each leave AMV without a level in 97 <!-- claim: err10_no_level --> % of the draws, but the capacity of CMV at cycle `200` then runs from 64 <!-- claim: err10_p5_CMV --> to 99 <!-- claim: err10_p95_CMV --> % (5th to 95th percentile). The levels also move with the current and the voltage limits.
- **Misprints in the paper (pp. 10739, 10740).** Eq. 10 has the same sign on all four currents; the diffusion coefficients carry three different units; Eqs. 11 and 12 lack the resistance term that the text announces. The page's readings meet all 7 <!-- claim: c1_hits --> printed end capacities.
- **Expectation of the paper (p. 10742).** Without side reactions it expects the concentrations and the capacity to reach a steady state for AMV as well, and gives no level. With the printed coefficients its equations approach the empty cell, where the capacity is zero.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the stepping route solved by `pymrm.newton`, the matrix-exponential route, the closed forms, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
