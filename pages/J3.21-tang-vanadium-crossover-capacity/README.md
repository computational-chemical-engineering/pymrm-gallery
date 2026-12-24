# J3.21: Tang, Bao and Skyllas-Kazacos (2011): where vanadium crossover leaves the capacity of a flow battery

Tang, Bao and Skyllas-Kazacos (2011) put measured diffusion coefficients of the four vanadium ions into a mixed-tank model of a vanadium flow battery and cycle it 200 times between two voltage limits. The page rebuilds the model from the printed equations, meets the seven end capacities printed in the figures, and follows the three membranes to where the model ends.

- **Structures:** `S1` (balances of well-mixed tanks)
- **Reference:** A. Tang, J. Bao and M. Skyllas-Kazacos, J. Power Sources 196, 10737-10747 (2011), doi `10.1016/j.jpowsour.2011.09.003`. Knehr et al. (2012), J. Electrochem. Soc. 159, A1446-A1459, doi `10.1149/2.017209jes`, and Neyhouse et al. (2022), J. Electrochem. Soc. 169, 090503, doi `10.1149/1945-7111/ac86aa`, were read for the quoted statements only.
- **Data:** the paper's own simulated curves, DIGITISED from vector graphics (tier 6), no measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A vanadium flow battery loses capacity when vanadium ions leak through its membrane (crossover) and pile up in one of the two tanks.
**In the leak model of Tang, Bao and Skyllas-Kazacos (2011), run from equal tanks at 60 mA/cm² and `1.7/1.1 V` but past its `200` cycles, the membrane that leaks least, Selemion AMV, fades slowest at first and ends worst: its capacity runs down towards zero, while the two leakier membranes settle, near 85 <!-- claim: level_CMV --> % of the first cycle for Selemion CMV and near 89 <!-- claim: level_N115 --> % for Nafion 115.**
The paper already shows the slow start of AMV, its lowest capacity at cycle `200` and the role of the relative leak coefficients (pp. 10741, 10742); where each cell ends is worked out here.
With the coefficient ratios of AMV the negative tank loses vanadium at every state of charge, at any current and voltage limits, so the loss goes on until capacity is zero.
The model has diffusion only and one set of measured coefficients; in a real cell the current and the water also carry vanadium and can turn the direction of the loss, so this is no advice on choosing a membrane.

**Course of AMV.** It keeps 37 <!-- claim: amv_kept_1000 --> % after `1000` cycles. A balance puts the end at about 664 <!-- claim: amv_zero_h --> h of cycling.

**When a loss stops.** For equal tanks and a current that can complete the charge, a loss from the negative tank stops above zero if `k2 < 3 k4`, and one from the positive tank if `k5 < 3 k3` (`k2` to `k5` belong to V²⁺ to V⁵⁺). The reverse is certain only for nearly full charge and discharge. Unequal volumes are not covered.

**How firm.** With random errors of `10 %` in each coefficient AMV has no level in 97 <!-- claim: err10_no_level --> % of the draws, but CMV then keeps between 64 <!-- claim: err10_p5_CMV --> and 99 <!-- claim: err10_p95_CMV --> % at cycle `200` (5th to 95th percentile). No measurement supports the levels.

**Remixing** means a return to the start state, its cost not counted. The capacity stays at or above `95 %` up to cycle 66 <!-- claim: last_95_AMV --> for AMV, 42 <!-- claim: last_95_N115 --> for Nafion 115 and 29 <!-- claim: last_95_CMV --> for CMV. Do not choose a membrane by this order: it changes with the limit and with errors in the coefficients.

**Check.** With the misprints of Eqs. 10 to 12 and of the units repaired, the model meets all 7 <!-- claim: c1_hits --> printed end capacities.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the stepping route solved by `pymrm.newton`, the matrix-exponential route, the closed forms, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
