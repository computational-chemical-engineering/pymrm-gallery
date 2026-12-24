# J8.1: Velardi and Barresi (2008): vial freeze-drying, and the heat that an effective shelf coefficient leaves out

Velardi and Barresi (2008) model primary freeze-drying in a glass vial: ice below, a dried cake above, a sublimation front that moves down, and a glass wall beside both. The page rebuilds the detailed model and tests the effective shelf coefficient that the paper computes for a model without a wall.

- **Structures:** `S12` (moving front), `S4` (transient), `S7` (product and glass coupled in two layers)
- **Reference:** S. A. Velardi and A. A. Barresi, Chem. Eng. Res. Des. 86, 9-22 (2008), doi `10.1016/j.cherd.2007.10.007` (journal page = PDF page + 8)
- **Data:** Tables 1 and 3, printed (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In freeze-drying, the ring of glass under the wall of a vial takes heat from the shelf too: Velardi and Barresi (2008) compute that this shortens primary drying by `16.2 %` for a vial shielded from radiation, and the page's model of the same case gives about the same cut. A model without a wall therefore needs a larger shelf coefficient. The paper's value for a comparison of its two models, `20.25 W/m²/K`, is computed from the temperature drop over the ice and misses the 12 % <!-- claim: c3_glass_share --> of the heat that rises in the glass: on this page drying then takes 7 % <!-- claim: c5_time_2025_min --> to 9 % <!-- claim: c5_time_2025_max --> longer than with the wall, a difference that the paper's Fig. 7 does not show. The coefficient of all the heat, 22.8 <!-- claim: c6_Kv_heat --> W/m²/K, gives the time within 1 % <!-- claim: c6_time_heat -->. To measure it, take the heat from the weight loss of the vial, and divide by the inner cross-section and by the temperature difference between the shelf and the bottom of the product.**

- **Cut** 15.1 % <!-- claim: c2_cut_II_975 --> to 16.2 % <!-- claim: c2_cut_IIb_15 -->; with 22.8 <!-- claim: c6_Kv_heat --> the highest front temperature is 0.3 <!-- claim: c7_Tmax_heat_min --> to 0.7 <!-- claim: c7_Tmax_heat_max --> K high.
- **Weight loss** on the page's transient run gives 22.2 <!-- claim: c6_Kwl_min --> to 22.5 <!-- claim: c6_Kwl_max --> W/m²/K and drying 1 % <!-- claim: c6_time_wl_min --> to 2 % <!-- claim: c6_time_wl_max --> longer than with the wall. Tested on the page's model only, not on a measured weight loss.
- **Not reproduced:** drying times are 0.885 <!-- claim: c9_time_over_printed_min --> to 0.953 <!-- claim: c9_time_over_printed_max --> times those of Table 3; no cause named. A one-input repair of case 1, made in both models, keeps the 7 % <!-- claim: c5_time_2025_min --> to 9 % <!-- claim: c5_time_2025_max -->: then drying takes 7.5 % <!-- claim: c5_both_min --> to 9.4 % <!-- claim: c5_both_max --> longer.
- **Fig. 7** shows `20.25` following the detailed model ("fairly good") to about `9.2 h` (by eye; no time printed). Here fronts differ by 0.9 <!-- claim: c12_fig7_gap_min --> to 1.1 <!-- claim: c12_fig7_gap_max --> K at `4 to 8 h`. Table 3 does not fit either: if case 1 has case 2's `17.68` and other resistances only weaken its effect, with `20.25` the bound is 9.6 <!-- claim: c12_fig7_bound --> h.
- **Estimate of `20.25`.** `17.68` x area ratio x share of the ice in the axial conductance is 20.33 <!-- claim: c4_product -->; Eq. 57 averages 20.08 <!-- claim: c3_Kv_eq57 --> (steady, over height) or 19.90 <!-- claim: c3_Kv_eq57_time_mean --> (transient, over time; the paper gives no average). At four times the glass conductivity the estimate is 22 % <!-- claim: c4_estimate_gap_lg4 --> low.
- **Area rule** (known; shielded vials): within `2 %` for single changes; outside at 10 <!-- claim: c8_corners_outside --> of `32` corner combinations (0.884 <!-- claim: c8_corner_min --> to 1.067 <!-- claim: c8_corner_max -->).
- **Misprints** (Table 1): vapour pressure in bar with `(1 - T/273.156)`; latent heats need `10³`, labels exchanged.
- **Limits.** CHOSEN: water vapour pressure, vapour viscosity, glass density and heat capacity. Thresholds set after planning runs; no experiments.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the steady wall solution, quasi-steady drying, and the transient model on two front-fixed layers with pymrm), `test_model.py`, `data/` (Tables 1 and 3 and the check values, each with a sidecar).
