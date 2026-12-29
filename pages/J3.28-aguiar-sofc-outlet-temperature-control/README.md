# J3.28: Aguiar et al. (2005): why keeping the outlet hot at low load cools most of a long, methane-fed, co-flow fuel cell

Aguiar, Adjiman and Brandon calculate a solid oxide fuel cell that reforms methane inside (part I, 2004) and a controller that holds its fuel outlet at `1123 K` by changing the air flow (part II, 2005). The page rebuilds the cell and the controller, takes the cooling of the cell apart, finds the cell length and the feed at which the voltage loss ends, and tests the stability of the cell and of the controlled cell.

- **Structures:** `S4` (two plates that conduct and store heat), `S7` (two gases and two solids), `S10` (local current, shift equilibrium and quasi-steady gases, one voltage)
- **Reference:** P. Aguiar, C. S. Adjiman and N. P. Brandon, J. Power Sources 147, 136-147 (2005), doi `10.1016/j.jpowsour.2005.01.017` (journal page = PDF page + 135), and part I, J. Power Sources 138, 120-136 (2004), doi `10.1016/j.jpowsour.2004.06.040` (journal page = PDF page + 119).
- **Data:** Tables 3 and 4 as printed; Figs. 4, 5 and 7 to 11 of part II and Figs. 7 and 8 of part I, DIGITISED (tier 6: the authors' own simulations); independent check values. No measurement of this cell exists in the papers. The NIST data are those of `D3.8`.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**By calculation, in a long, methane-fed solid oxide fuel cell with fuel and air in co-flow, cutting the cooling air at low load to keep the outlet hot makes most of the cell colder and lowers its voltage. In the cell of Aguiar et al. (2005), 0.4 <!-- claim: len_base --> m long and here calculated at 40 <!-- claim: pct_02 --> % of its design load, the first 84 % <!-- claim: c5_cross --> of the length is then colder than when the air simply follows the load, the voltage is 27 <!-- claim: c5_loss --> mV lower, and the temperature climbs three times as steeply towards the outlet. Less air brings less heat to the inlet, where the reforming takes heat up; the colder part then passes less current, and the current moves with its heat to the hot end. The authors report the lower voltage and mean temperature at 60 <!-- claim: pct_03 --> % load and growing oscillations at 40 <!-- claim: pct_02 --> %, and propose a lower outlet temperature at low load; in this calculation the cell alone is stable at 40 <!-- claim: pct_02 --> % load, and it swings once the controller, as read from their curves, is connected. In a cell of 0.1 <!-- claim: len_short --> m the voltage loss at this load is gone, but the steeper climb is not.**

- **Why, in no fixed shares.** With less air and every part keeping its current, the mean plate temperature changes by -5.5 <!-- claim: cause_air --> K; with the current free to move, by -24.0 <!-- claim: c5_dT --> K. In the other order the current alone gives -10.3 <!-- claim: cause_cur1 --> K.
- **Where the voltage loss ends.** At `0.2 A/cm²` a held cell of `0.1 m` gives 17.7 <!-- claim: c19_dU --> mV more, although its first 30 % <!-- claim: c19_cross --> is still colder. The loss is zero at 0.130 <!-- claim: zero_L --> m, the plate still colder on average (-12 <!-- claim: zero_dT --> K). At `0.1 A/cm²` the cell of `0.1 m` loses voltage; cause not established.
- **Stability.** With the controller read from the curves, the load at which a small swing starts to grow is 0.27 <!-- claim: c12_load --> A/cm², and it grows at lower loads; this limit moves with the conductivity chosen for the air (R2). Of 200 <!-- claim: c11_kept --> random controllers that redraw the curves, 2 <!-- claim: c11_not_growing --> damp it at `0.2 A/cm²`; we had expected none.
- **Limits.** Gas conductivities, heat capacities and controller units are not printed but chosen or inferred. Not met: the anode limiting currents at 50 to 85 % utilisation, the fall of the plate temperature at the inlet and the `45 %` reforming share. That fall depends on the grid, which is not printed. Only co-flow was computed.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the linearised loop, the time runs, the reuse functions, then the page's studies as functions of one set of options), `test_model.py`, `data/` (each file with a provenance sidecar).
