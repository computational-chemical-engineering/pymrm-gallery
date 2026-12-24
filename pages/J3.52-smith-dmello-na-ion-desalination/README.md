# J3.52: Smith and Dmello (2016): a sodium-ion desalination cell, and what a faster reaction would save

Smith and Dmello (2016) model a desalination cell with two equal electrodes that take up sodium, water flowing along both, and a membrane that blocks sodium. The page rebuilds the two-dimensional model from the paper and the authors' Comment, splits the cell voltage into its parts, and repeats the runs with faster reactions.

- **Structures:** `S4`, `S6`, `S7`, `S10`
- **Reference:** K. C. Smith and R. Dmello, J. Electrochem. Soc. 163(3), A530-A539 (2016), doi `10.1149/2.0761603jes`; the authors' Comment, doi `10.1149/2.0601610jes`, corrects three relations and is used here. K. C. Smith, Electrochim. Acta 230, 333 (2017), was read as a manuscript.
- **Data:** Tables II and III as printed; Figs. 2, 5, 7 and 8, DIGITISED model curves (tier 6, no measurements); independent check values; four offline variants of a second code; refined runs of `model.py`. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Smith and Dmello (2016) compute that a desalination cell needs more energy with electrodes of NaTi2(PO4)3 than with Na0.44MnO2, and name the slower reaction as a cause. In their model the difference is indeed mostly the voltage that drives the reaction: 0.37 <!-- claim: refined_reaction_gap --> of 0.43 <!-- claim: refined_gap --> kWh per m3 of water in the first discharge. A faster reaction would still save little of it: with both rate constants ten times larger, their own Table III leaves 0.32 <!-- claim: table3_gap_k10 --> of a difference of 0.42 <!-- claim: table3_gap_k1 -->, and with no reaction loss at all the model leaves about three quarters. The potential of NaTi2(PO4)3 hardly changes with its sodium content, so little spreads the reaction along the channel; a faster reaction gathers the current in a moving front, and the loss returns as ohmic drop and membrane potential.**

The first two numbers come from runs on a refined grid; the page's grid gives 0.36 <!-- claim: reaction_gap --> of 0.43 <!-- claim: gap -->.

- **The cause.** One property of the NTP cell is changed: its potential plateau is made eight times steeper. A fast reaction then saves 86 % <!-- claim: saved_tilted --> of the reaction loss instead of 37 % <!-- claim: saved_NTP -->.
- **What is in print.** The paper reports that a tenfold faster reaction lowers the energy by only "4-9%" (p. A534). Smith (2017, manuscript p. 14) names the membrane potential as the cause of the moving reaction zone and (manuscript pp. 16-17) the high current density at the inlet as the cause of polarization, for a stack with flow channels. The page adds the split, the comparison of the two cells with fast reactions, and the test of the slope.
- **Against the paper.** Four energies of Table III are met within 3.1 % <!-- claim: table3_worst -->, and all are low. Grid and time step do not explain this; the paper prints neither its grid nor its time step, so no cause is named.
- **A flat potential in closed form.** Without reaction loss and ohmic drop, one front costs 2.22 <!-- claim: front_flat --> times the thermodynamic minimum. This is not the number of NTP, whose potential rises at the ends of its range.
- **Salt removal in closed form.** A balance on the water left in the pores gives the 31 drawn removals within 1.67 <!-- claim: removal_gap --> percentage points, without a fitted constant.
- **Misprints in the paper.**
  - Table III (p. A535) lists the rate constants of NTP in reverse order; the text (p. A534) requires the other order, which the page uses.
  - The validation profile for a stationary reservoir (p. A533) has a factor 2 too many in its denominator: it is 0.500 <!-- claim: reservoir_ratio --> of the solution. The Comment does not list this.
  - The abstract compares `0.74 kWh/m³` at `63 %` removal with the minimum for `68 %`. Against the minimum for `63 %` the ratio is 1.79 <!-- claim: excess_63 -->.
  - The pore velocity is printed as porosity times superficial velocity (p. A534); the Comment corrects this. Superficial velocity over porosity gives 56 <!-- claim: pore_velocity_um_s --> µm/s, the printed value.
- **Limits.** All numbers are model results for one thickness, salinity and water recovery, first cycle. The conductivity against salt concentration and the salt flux at the membrane are not printed and are CHOSEN. The page's grid gives the reaction losses up to 3.0 % <!-- claim: grid_error_reaction --> low against the refined runs. Every threshold was set with the values known, some after trial runs of the page.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (materials, potentials, the cell, the split and the closed forms), `test_model.py`, `data/` (each file with a provenance sidecar).
