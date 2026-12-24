# J8.1: Velardi and Barresi (2008): vial freeze-drying, and the heat that an effective shelf coefficient leaves out

Velardi and Barresi (2008) model primary freeze-drying in a glass vial: ice below, a dried cake above, a sublimation front that moves down, and a glass wall beside both. The page rebuilds the detailed model and tests the effective shelf coefficient that the paper computes for a model without a wall.

- **Structures:** `S12` (moving front), `S4` (transient), `S7` (product and glass coupled in two layers)
- **Reference:** S. A. Velardi and A. A. Barresi, Chem. Eng. Res. Des. 86, 9-22 (2008), doi `10.1016/j.cherd.2007.10.007` (journal page = PDF page + 8)
- **Data:** Tables 1 and 3, printed (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In freeze-drying, the glass wall of a vial takes heat from the shelf too, through its bottom rim: Velardi and Barresi (2008) compute that this shortens primary drying by `16.2 %` for a vial shielded from radiation, and the page's model gives nearly the same cut. A model without a wall therefore needs a larger shelf coefficient, one that counts all the heat. The paper's `20.25 W/m²/K`, computed from the temperature drop over the ice, leaves out the 12 % <!-- claim: c3_glass_share --> that rises in the glass: with the same inputs in both models, drying on this page takes 7 % <!-- claim: c5_time_2025_min --> to 9 % <!-- claim: c5_time_2025_max --> longer than with the wall, while the two curves in the paper's Fig. 7 end together, which different inputs in the paper's two runs could explain. The coefficient of all the heat, 22.8 <!-- claim: c6_Kv_heat --> W/m²/K, gives the time within 1 % <!-- claim: c6_time_heat -->. A weight-loss test gives nearly that coefficient: divide the heat of sublimation of the lost mass by the inner cross-section of the vial and by the time integral of the shelf temperature minus the product temperature at the bottom (the paper's Eqs. 52 and 53).**

- **Weight loss.** On the page's transient wall model this gives 22.2 <!-- claim: c6_Kwl_min --> to 22.5 <!-- claim: c6_Kwl_max --> W/m²/K. That checks a heat balance on one model; no measured weight loss is tested. Multiply a coefficient per outer cross-section by the area ratio first, `1.30` here.
- **Radiation.** For a vial that also receives radiation, Table 3 gives a cut of 7.8 % <!-- claim: c2_cut_printed_radiation --> of the time of case 3; the paper prints `5.4 %`, the same step over the time of case 1. All else here is for shielded vials.
- **Table 3.** With the printed inputs the page's drying times are 5 % <!-- claim: c9_short_min --> to 12 % <!-- claim: c9_short_max --> shorter than the paper's, cause not established.
- **Fig. 7.** One possible reading is different inputs in the two models. With a shelf at 264.9 <!-- claim: c13_shelf --> K instead of the printed `268.15 K` and 12.5 <!-- claim: c13_pressure --> Pa of water vapour, both fitted to case 1 of Table 3, the wall model gives case 2, 9.3 <!-- claim: c13_case2_time --> h. The model without a wall, with `20.25` and the printed shelf temperature, then ends at 9.3 <!-- claim: c13_I_time --> h too. A larger heat of sublimation instead of the lower shelf temperature does nearly the same. With either set in both models, `20.25` still takes 7.5 % <!-- claim: c13_equal_min --> to 8.7 % <!-- claim: c13_equal_max --> longer than the wall model. The paper does not say that its inputs differed.
- **Limits.** The water vapour pressure, vapour viscosity, and glass density and heat capacity are not printed for these runs and were chosen. Two misprints in Table 1 are repaired (vapour pressure formula, latent heats). Thresholds were set after planning runs. No experiment is used.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the steady wall solution, quasi-steady drying, and the transient model on two front-fixed layers with pymrm), `test_model.py`, `data/` (Tables 1 and 3 and the check values, each with a sidecar).
