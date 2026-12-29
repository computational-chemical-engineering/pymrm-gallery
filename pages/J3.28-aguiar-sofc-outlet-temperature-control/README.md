# J3.28: Aguiar et al. (2005): why keeping the outlet hot at low load cools most of a long, methane-fed fuel cell

Aguiar, Adjiman and Brandon calculate a solid oxide fuel cell that reforms methane inside (part I, 2004) and a controller that holds its fuel outlet at `1123 K` by changing the air flow (part II, 2005). The page rebuilds the cell and the controller, takes the cooling of the cell apart, finds the cell length and the feed at which it ends, and tests the stability of the cell and of the controlled cell.

- **Structures:** `S4` (two plates that conduct and store heat), `S7` (two gases and two solids), `S10` (local current, shift equilibrium and quasi-steady gases, one voltage)
- **Reference:** P. Aguiar, C. S. Adjiman and N. P. Brandon, J. Power Sources 147, 136-147 (2005), doi `10.1016/j.jpowsour.2005.01.017` (journal page = PDF page + 135), and part I, J. Power Sources 138, 120-136 (2004), doi `10.1016/j.jpowsour.2004.06.040` (journal page = PDF page + 119).
- **Data:** Tables 3 and 4 as printed; Figs. 4, 5 and 7 to 11 of part II and Figs. 7 and 8 of part I, DIGITISED (tier 6: the authors' own simulations); independent check values. No measurement of this cell exists in the papers. The NIST data are those of `D3.8`.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**At low load, cutting the cooling air to keep the outlet of this fuel cell hot makes most of the cell colder. Aguiar et al. (2005) saw this and advised a cooler outlet; this page shows where, why and how much. At `40 %` of the design load, keeping the outlet at its design temperature instead of letting it cool by 46 <!-- claim: c5_drop --> K makes the first 84 % <!-- claim: c5_cross --> of the cell colder, costs 27 <!-- claim: c5_loss --> mV and makes the climb of the temperature towards the outlet three times as steep: less air brings less heat to the inlet, where methane is reformed, and the current, with its heat, moves to the hot end. The cell itself would stay in that state, but with the published controller, as read from the paper's curves, it swings with growing amplitude. This is a calculation for one cell, `0.4 m` long and fed with almost unreformed methane; in a cell of `0.1 m`, or with half of the methane reformed upstream, the voltage loss at this load is gone.**

- **Cause.** With the current profile kept, less air changes the mean plate temperature by -5.5 <!-- claim: cause_air --> K; once the current may move, by -24.0 <!-- claim: c5_dT --> K.
- **Heat balance.** With a closed balance the loss is 25.3 <!-- claim: loss_closed --> mV, and 22.8 <!-- claim: loss_reversible --> mV if the reforming may also run backwards.
- **Where it ends.** Held at `0.2 A/cm²`, a cell of `0.1 m` gains 17.7 <!-- claim: c19_dU --> mV; at `0.1 A/cm²` it loses again. Length and interconnect conductivity act through one conduction number, whose critical value changes with load and feed.
- **Stability.** With the controller as read, the critical load is 0.27 <!-- claim: c12_load --> A/cm²; at lower loads a swing grows. Of 200 <!-- claim: c11_kept --> random controllers that redraw the curves, 2 <!-- claim: c11_not_growing --> are damped at `0.2 A/cm²`; the rule set beforehand was none. The paper's sentence that "no stable solution exists for this case" (p. 145) holds here for the cell with its controller.
- **Not printed:** gas conductivities and heat capacities, standard potential, the pressure rule, the units of the controller. They are chosen or inferred here.
- **Limits and slips.** Behind the inlet the plate falls more steeply than the paper states (grid-dependent). The paper's `45 %` share of reforming heat is not met. Part II names Section `3.1` for the controller constants (p. 145; they are in `3.2`) and Figs. 5 and 11 for the gradients (p. 141; Figs. 7 and 11).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the linearised loop, the time runs, the reuse functions, then the page's studies as functions of one set of options), `test_model.py`, `data/` (each file with a provenance sidecar).
