# C1.7: Ardagh et al. (2019): how fast is it worth switching a catalyst?

The model of Ardagh, Abdelrahman and Dauenhauer (2019) for a catalyst whose binding energy is switched between two values by a square wave, rebuilt from the paper and its supporting information. The page computes the exact periodic rates, looks at the fall that the paper's table shows at the highest frequencies, and puts the switched surface in a porous layer that diffusion must feed.

- **Structures:** `S4` (diffusion in a layer over time), `S1` (surface balances)
- **Reference:** M. A. Ardagh, O. A. Abdelrahman and P. J. Dauenhauer, ACS Catal. 9(8), 6929-6937 (2019), doi `10.1021/acscatal.9b01606` (journal page = PDF page + 6928), with its supporting information. Later work read for credit: Foley and Razdan, iScience 27, 109543 (2024); Canavan et al., ACS Catal. 15, 17024-17039 (2025), accepted manuscript. Herz, Ind. Eng. Chem. Res. 54, 4095-4102 (2015), was read as an abstract only.
- **Data:** Table S1 of the supporting information (tier 3): simulated values of the authors, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Switching the binding energy of a catalyst to and fro can beat the best steady catalyst: 108 <!-- claim: gain_mixed --> times in the well-mixed model of Ardagh et al. (2019), for a square wave of `0.6 eV`. In that model the rate levels off when the switching gets faster and does not fall again; the fall in their table, for this wave near `10^7` Hz, comes out of the same equations when a run is stopped after about 2e5 <!-- claim: run_median --> cycles. In a porous catalyst the reactant must also diffuse in. In the layer of `0.5 mm` computed here about half of the gain is left, and switching at `10 Hz` already gives almost two thirds of what any faster switching can give. How much is left follows from the usual test for diffusion in a catalyst pellet, with the cycle-averaged rate in it.**

- **Conditions.** `150 °C`, `100 bar`, `1 %` yield, slope of the activation energy `0.8`; flat slab, one temperature, no film. Chosen: effective diffusivity `3e-8 m²/s`, printed density for the porous pellet.
- **The fall is a reading.** The paper states that its averages were taken after the oscillation had become stable (pp. 6933 and 6935), and it does not print the number of cycles behind the table. Of the 24 <!-- claim: run_n --> cells that can tell, 21 <!-- claim: run_cells --> give a number within `20 %` of `2e5` (`1.0 eV` at `10^8` Hz: 8.8e4 <!-- claim: run_odd -->). Starting at `0.04 eV`, 13 <!-- claim: run_cells_004 --> do.
- **Known before.** The constant rate at high frequency: Foley and Razdan (2024), who find a band for other scaling relations, and Canavan et al. (2025). We found no porous layer with a switched catalyst in the texts we could read.
- **The layer.** The gain is 52 <!-- claim: gain_layer --> over the best steady catalyst in that layer. The part kept is 0.48 <!-- claim: kept_layer -->; with three times the diffusivity 0.76 <!-- claim: kept_de3 -->, with a third 0.28 <!-- claim: kept_third -->, in a sphere of `3 mm` 0.42 <!-- claim: kept_sphere -->.
- **The rule, for fast switching.** Count the turnovers per site, well mixed, while diffusion supplies one molecule per site. At `5.8` about half is kept, below about `0.7` at least nine tenths (nine cases).
- **Agreement.** Level rates within `10 %` in 30 <!-- claim: level_cells --> of `30` cells, all rows to `10^5` Hz in 74 <!-- claim: all_cells --> of `100` (our rule asked for `90`); cause not found.
- **Printed twice.** Base surface enthalpy `0 kJ/mol` (p. 6935), but `8.95 kJ/mol` from the printed energies.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (kinetics, exact periodic state, stopped runs, the porous layer with pymrm, its closed limit and `supply_check`), `test_model.py`, `data/` (Table S1 and the check values, each with a provenance sidecar).
