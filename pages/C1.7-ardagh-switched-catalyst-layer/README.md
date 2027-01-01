# C1.7: Ardagh et al. (2019): how fast is it worth switching a catalyst?

The model of Ardagh, Abdelrahman and Dauenhauer (2019) for a catalyst whose binding energy is switched between two values by a square wave, rebuilt from the paper and its supporting information. The page computes the exact periodic rates, sets them beside the paper's table, which falls at the highest frequencies, and puts the switched surface in a porous layer that diffusion must feed.

- **Structures:** `S4` (diffusion in a layer over time), `S1` (surface balances)
- **Reference:** M. A. Ardagh, O. A. Abdelrahman and P. J. Dauenhauer, ACS Catal. 9(8), 6929-6937 (2019), doi `10.1021/acscatal.9b01606` (journal page = PDF page + 6928), with its supporting information. Later work read for credit: Foley and Razdan, manuscript LLNL-JRNL-826507 (2021) and iScience 27, 109543 (2024); Canavan et al., ACS Catal. 15, 17024-17039 (2025), accepted manuscript; Dauenhauer, arXiv `2511.16701` (2025). Herz, Ind. Eng. Chem. Res. 54, 4095-4102 (2015), was read as an abstract only.
- **Data:** Table S1 of the supporting information (tier 3): simulated values of the authors, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A catalyst whose hold on its molecules (the binding energy) is switched to and fro fast enough can beat the best steady catalyst: in our solution of the well-mixed model of Ardagh et al. (2019), the paper's square wave of `0.6 eV` (`−0.10` to `+0.50 eV`) at `1000 Hz` or faster makes 108 <!-- claim: gain_mixed --> times as much product per site (`113` times by the rates that the paper prints), and the same wave slower than 0.21 <!-- claim: f_even --> Hz makes less than the steady catalyst. In our periodic solution of their equations the high rate stays level however much faster the switching gets; their table shows a fall above `10^6` Hz, and we do not know why the two differ. In a porous catalyst the reactant must also diffuse in: in the layer of `0.5 mm` computed here about half of the gain is left, and switching at `10 Hz` already gives almost two thirds of what faster switching can give. For fast switching, the part that is left can be estimated with the usual test for diffusion in a catalyst pellet, with the cycle-averaged rate in it.**

- **The fall: one reading, no known cause.** Runs that start from the steady catalyst and stop after about 2e5 <!-- claim: run_median --> cycles give most of it. Of the 24 <!-- claim: run_n --> printed rates part-way in the fall, 21 <!-- claim: run_cells --> fit that number within `20 %` by the part of the distance covered, 9 <!-- claim: rate_cells --> by the rate itself. The paper states that its oscillations had become stable (pp. 6933, 6935), and prints no number of cycles.
- **That 21 depends on our choices:** 6 <!-- claim: run_cells_m005 --> to 23 <!-- claim: run_cells_002 --> with other start states, 5 <!-- claim: run_cells_equal --> to 20 <!-- claim: run_cells_fit --> with other end points.
- **A missed check.** Up to `10^5` Hz 74 <!-- claim: all_cells --> of `100` rates agree within `10 %`; we asked for `90`.
- **The layer** (slab, chosen diffusivity) keeps 0.48 <!-- claim: kept_layer --> of the rate; with a third of the diffusivity 0.28 <!-- claim: kept_third -->, with three times 0.76 <!-- claim: kept_de3 -->.
- **The rule (slab, fast switching).** Group = well-mixed rate per site × sites per volume × depth² / (effective diffusivity × gas concentration). About half is kept at `5.8`, at least nine tenths at `0.7` (best end points); a sphere keeps less.
- **Known before.** Constant rate at high frequency: Foley and Razdan (2021, 2024), Canavan et al. (2025).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (kinetics, exact periodic state, stopped runs, the porous layer with pymrm, its closed limit and `supply_check`), `test_model.py`, `data/` (Table S1 and the check values, each with a provenance sidecar).
