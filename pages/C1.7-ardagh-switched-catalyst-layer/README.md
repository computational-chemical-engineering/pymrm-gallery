# C1.7: Ardagh et al. (2019): how fast is it worth switching a catalyst?

The model of Ardagh, Abdelrahman and Dauenhauer (2019) for a catalyst whose binding energy is switched between two values by a square wave, rebuilt from the paper and its supporting information. The page computes the exact periodic rates, sets them beside the paper's table, which falls at the highest frequencies, and puts the switched surface in a porous layer that diffusion must feed.

- **Structures:** `S4` (diffusion in a layer over time), `S1` (surface balances)
- **Reference:** M. A. Ardagh, O. A. Abdelrahman and P. J. Dauenhauer, ACS Catal. 9(8), 6929-6937 (2019), doi `10.1021/acscatal.9b01606` (journal page = PDF page + 6928), with its supporting information. Later work read for credit: Foley and Razdan, manuscript LLNL-JRNL-826507 (2021) and iScience 27, 109543 (2024); Canavan et al., ACS Catal. 15, 17024-17039 (2025), accepted manuscript; Dauenhauer, arXiv `2511.16701` (2025). Herz, Ind. Eng. Chem. Res. 54, 4095-4102 (2015), was read as an abstract only.
- **Data:** Table S1 of the supporting information (tier 3): simulated values of the authors, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A catalyst whose hold on its molecules (the binding energy) is switched to and fro can beat the best steady catalyst: in the well-mixed model of Ardagh et al. (2019), with a square wave of `0.6 eV`, it makes 108 <!-- claim: gain_mixed --> times as much product per site. In our periodic solution of their equations that rate stays level however fast the switching gets; their table shows a fall above `10^6` Hz, and we do not know why the two differ. In a porous catalyst the reactant must also diffuse in: in the layer of `0.5 mm` computed here about half of the gain is left, and switching at `10 Hz` already gives almost two thirds of what faster switching can give. For fast switching, the part that is left can be estimated with the usual test for diffusion in a catalyst pellet, with the cycle-averaged rate in it.**

- **One reading of the fall, for the table only:** runs stopped after about 2e5 <!-- claim: run_median --> cycles. Of the 24 <!-- claim: run_n --> cells that can tell, 21 <!-- claim: run_cells --> give a number within `20 %` of `2e5` when the part of the way from start to level is compared, 9 <!-- claim: rate_cells --> when the printed rate itself is. The paper states that its oscillations had become stable (pp. 6933, 6935) and prints no number of cycles. Started at `0.04 eV`, as the SI listing, 13 <!-- claim: run_cells_004 --> do.
- **End points chosen by us except at `0.6 eV`.** Level rates within `10 %` in 30 <!-- claim: level_cells --> of `30` cells; with equal rates on the exact sides of the volcano curve in 1 <!-- claim: level_cells_equal -->, on lines fitted over a range of our choice, which matters much, in 24 <!-- claim: level_cells_fit -->. Then 5 <!-- claim: run_cells_equal --> and 20 <!-- claim: run_cells_fit --> of the `24` give `2e5` cycles.
- **A missed check.** All rows to `10^5` Hz: 74 <!-- claim: all_cells --> of `100`; our rule asked for `90`.
- **The layer** (slab, no film, chosen diffusivity `3e-8 m²/s`) keeps 0.48 <!-- claim: kept_layer --> of the rate; three times the diffusivity 0.76 <!-- claim: kept_de3 -->, a third 0.28 <!-- claim: kept_third -->, a sphere of `3 mm` 0.42 <!-- claim: kept_sphere -->.
- **The rule, for fast switching.** Count the well-mixed turnovers per site while diffusion supplies one molecule. At `5.8` about half is kept, at `0.7` at least nine tenths (nine cases, each with the best end points for its amplitude; both moved by `0.1 eV`: 0.41 <!-- claim: kept58_up --> and 0.57 <!-- claim: kept58_down --> at `5.8`).
- **Known before.** Constant rate at high frequency, periodic solution: Foley and Razdan (2021, 2024); Canavan et al. (2025).
- **Base surface enthalpy.** The text gives `0 kJ/mol` (p. 6935). The printed energies give `8.95`, which the SI listing computes and this page uses.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (kinetics, exact periodic state, stopped runs, the porous layer with pymrm, its closed limit and `supply_check`), `test_model.py`, `data/` (Table S1 and the check values, each with a provenance sidecar).
