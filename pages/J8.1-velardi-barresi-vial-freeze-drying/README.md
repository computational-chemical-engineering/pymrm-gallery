# J8.1: Velardi and Barresi (2008): vial freeze-drying, and the heat that an effective shelf coefficient leaves out

Velardi and Barresi (2008) model primary freeze-drying in a glass vial: ice below, a dried cake above, a sublimation front that moves down, and a glass wall beside both. The page rebuilds the detailed model and tests the effective shelf coefficient that they propose for a model without a wall.

- **Structures:** `S12` (moving front), `S4` (transient), `S7` (product and glass coupled in two layers)
- **Reference:** S. A. Velardi and A. A. Barresi, Chem. Eng. Res. Des. 86, 9-22 (2008), doi `10.1016/j.cherd.2007.10.007` (journal page = PDF page + 8)
- **Data:** Tables 1 and 3, printed (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Velardi and Barresi (2008) compute that the glass wall of a vial shortens freeze-drying by `16.2 %`, because the ring of glass under the wall also takes heat from the shelf; a model of their case gives 15.1 % <!-- claim: c2_cut_II_975 --> to 16.2 % <!-- claim: c2_cut_IIb_15 -->. For a model without a wall they propose an effective shelf coefficient, `20.25 W/m²/K`, read from the temperature drop over the ice. It counts only the heat that the ice carries, and leaves out the 12 % <!-- claim: c3_glass_share --> that rises in the glass: with the same inputs drying then takes 7 % <!-- claim: c5_time_2025_min --> to 9 % <!-- claim: c5_time_2025_max --> longer than in the wall model. The coefficient of the total heat, 22.8 <!-- claim: c6_Kv_heat --> W/m²/K, gives the time within 1 % <!-- claim: c6_time_heat -->, with a maximum front temperature 0.3 <!-- claim: c7_Tmax_heat_min --> to 0.7 <!-- claim: c7_Tmax_heat_max --> K too high. So take the coefficient from the weight loss, not from temperatures in the ice.**

- **Not reproduced.** With the printed inputs the drying times are 0.885 <!-- claim: c9_time_over_printed_min --> to 0.953 <!-- claim: c9_time_over_printed_max --> times those of Table 3. Of six single changes that repair case 1, 5 <!-- claim: c9_repairs --> also repair the time of case 2, so no cause is named. In Fig. 7 of the paper the model with `20.25` ends together with the detailed model, at about `9.2 h` (read by eye).
- **Where `20.25` comes from.** `17.68` times the ratio of outer to inner cross-section times the share of the ice in the axial conductance is 20.33 <!-- claim: c4_product --> W/m²/K; the mean of Eq. 57 on the page's temperatures is 20.08 <!-- claim: c3_Kv_eq57 -->.
- **Area rule.** `Kv` per outer area times the area ratio gives the time of the wall model within `2 %` when one input changes at a time. At 10 <!-- claim: c8_corners_outside --> of the `32` combinations of the range ends it does not: the ratio runs from 0.884 <!-- claim: c8_corner_min --> to 1.067 <!-- claim: c8_corner_max -->. The rule is not a result of this page, and holds for shielded vials.
- **Misprints repaired** (Table 1, p. 15): the vapour pressure formula is in bar and its last bracket is `(1 - T/273.156)`; the two latent heats need the opposite sign in the power of ten, and their labels are exchanged.
- **Limits.** The paper does not print the water vapour pressure in the chamber, the vapour viscosity, or the density and heat capacity of the glass: these are CHOSEN. The base case and all thresholds were set after planning runs. Nothing here is tested against experiment.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the steady wall solution, quasi-steady drying, and the transient model on two front-fixed layers with pymrm), `test_model.py`, `data/` (Tables 1 and 3 and the check values, each with a sidecar).
