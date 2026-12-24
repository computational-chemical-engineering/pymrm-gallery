# J3.21: Tang, Bao and Skyllas-Kazacos (2011): where vanadium crossover leaves the capacity of a flow battery

Tang, Bao and Skyllas-Kazacos (2011) put measured diffusion coefficients of the four vanadium ions into a mixed-tank model of a vanadium flow battery and cycle it 200 times between two voltage limits. The page rebuilds the model from the printed equations, meets the seven end capacities printed in the figures, and follows the three membranes to where the model ends.

- **Structures:** `S1` (balances of well-mixed tanks)
- **Reference:** A. Tang, J. Bao and M. Skyllas-Kazacos, J. Power Sources 196, 10737-10747 (2011), doi `10.1016/j.jpowsour.2011.09.003`. Knehr et al. (2012), J. Electrochem. Soc. 159, A1446-A1459, doi `10.1149/2.017209jes`, and Neyhouse et al. (2022), J. Electrochem. Soc. 169, 090503, doi `10.1149/1945-7111/ac86aa`, were read for the quoted statements only.
- **Data:** the paper's own simulated curves, DIGITISED from vector graphics (tier 6), no measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the crossover model of Tang, Bao and Skyllas-Kazacos for a vanadium flow battery, the membrane that loses least in the first cycles is the only one of the three whose loss does not stop.** With the printed coefficients and no side reactions the capacity settles near 85 <!-- claim: level_CMV --> % of the first cycle for Selemion CMV and near 89 <!-- claim: level_N115 --> % for Nafion 115, while the Selemion AMV cell is at 37 <!-- claim: amv_kept_1000 --> % after `1000` cycles and at zero after about 664 <!-- claim: amv_zero_h --> h of cycling. With AMV the negative tank loses vanadium at every state of charge. If the tanks are remixed instead, AMV comes out first: to stay at or above `95 %` the model needs it every 66 <!-- claim: last_95_AMV --> cycles for AMV, 42 <!-- claim: last_95_N115 --> for Nafion 115 and 29 <!-- claim: last_95_CMV --> for CMV.

- **Condition, derived on the page.** For equal tanks, `k2 < 3 k4` is enough for a loss from the negative tank to stop above zero. The reverse needs nearly full charge and discharge; the page shows a counterexample.
- **Not in the model.** Water transfer, migration and convection, which can turn the direction of the net transfer (Knehr et al.). The page says nothing on how a real cell with AMV ends.
- **Coefficients.** Random errors of `10 %` in each leave AMV without a level in 97 <!-- claim: err10_no_level --> % of the draws, but the capacity of CMV at cycle `200` then runs from 64 <!-- claim: err10_p5_CMV --> to 99 <!-- claim: err10_p95_CMV --> % (5th to 95th percentile). The levels also move with the current and the voltage limits.
- **Remixing** is a return to the start state; the charge that separates the electrolyte again is not counted.
- **Misprints in the paper (p. 10740).** Eq. 10 has the same sign on all four currents; the diffusion coefficients carry three different units; Eqs. 11 and 12 lack the resistance term that the text announces. The page's readings meet all 7 <!-- claim: c1_hits --> printed end capacities.
- **Expectation of the paper (p. 10742).** It expects a steady state for AMV as well. Its equations with the printed coefficients do not reach one.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the stepping route solved by `pymrm.newton`, the matrix-exponential route, the closed forms, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
