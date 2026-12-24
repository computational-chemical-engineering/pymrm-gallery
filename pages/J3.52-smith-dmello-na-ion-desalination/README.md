# J3.52: Smith and Dmello (2016): a sodium-ion desalination cell, and what a faster reaction would save

Smith and Dmello (2016) model a desalination cell with two equal electrodes that take up sodium, water flowing along both, and a membrane that blocks sodium. The page rebuilds the two-dimensional model from the paper and the authors' Comment, splits the cell voltage into its parts, and repeats the runs with faster reactions.

- **Structures:** `S4`, `S6`, `S7`, `S10`
- **Reference:** K. C. Smith and R. Dmello, J. Electrochem. Soc. 163(3), A530-A539 (2016), doi `10.1149/2.0761603jes`; the authors' Comment, doi `10.1149/2.0601610jes`, corrects four relations and is used here. K. C. Smith, Electrochim. Acta 230, 333 (2017), was read as a manuscript.
- **Data:** Tables II and III as printed; Figs. 2, 5, 7 and 8, DIGITISED model curves (tier 6, no measurements); independent check values; four offline variants of a second code; refined runs and other offline runs of `model.py`. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Smith and Dmello (2016) model a cell that desalts water with two sodium-ion battery electrodes, and name the slow reaction of NaTi2(PO4)3 as the cause of its high voltage loss. With electrodes 1 mm thick at 51 A/m2 and full energy recovery, however, a reaction ten times faster saves only 0.15 <!-- claim: table3_saved_NTP --> kWh per m3 of desalinated water, 9 % <!-- claim: table3_saved_NTP_pct --> of the energy (their Table III). The potential of NaTi2(PO4)3 hardly changes with its sodium content, so a faster reaction narrows the zone of current that moves from the inlet to the outlet, and more than half of the reaction loss removed returns as ohmic drop and at the membrane. With electrodes 0.5 mm thick the same step saves 28 % <!-- claim: thin_saved_pct --> in this model; there the reaction loss is larger and the ohmic drop smaller.**

- **Against Na0.44MnO2 (NMO)**, at 1 mm, 51 A/m2, full recovery: the NaTi2(PO4)3 (NTP) cell needs 0.43 <!-- claim: refined_gap --> kWh/m3 more, 0.37 <!-- claim: refined_reaction_gap --> of it for the reaction (second code: 0.38 <!-- claim: conv_reaction_gap --> of 0.44 <!-- claim: conv_gap -->). Without recovery it needs less (Fig. 5d, at every current drawn for both).
- **Cause.** With an eight times steeper NTP plateau and its cut-off voltage, a fast reaction saves 86 % <!-- claim: saved_tilted --> of the reaction loss instead of 37 % <!-- claim: saved_NTP --> (refined: 34 % <!-- claim: refined_saved_NTP -->). Old cut-off: 75 % <!-- claim: saved_steep_oldcut -->. New cut-off, printed plateau: 44 % <!-- claim: saved_flat_newcut -->.
- **In print.** The moving zone and "4-9%" less energy at tenfold rate constants (p. A534); Smith (2017, manuscript pp. 14, 16-17) on the membrane potential and gathered current. New here: the split, the thinner electrode, the slope test.
- **Against the paper.** Table III is met within 3.1 % <!-- claim: table3_worst -->, all low; with 16 instead of 32 cells along the flow within 1.02 % <!-- claim: table3_worst_ny16 -->, so the unprinted grid may be why. In Fig. 5d (DIGITISED) the NMO cell is 7 % <!-- claim: fig5d_NMO_low_min --> to 8 % <!-- claim: fig5d_NMO_low_max --> low at 6 to 26 A/m2 and 17 % <!-- claim: fig5d_NMO_77 --> low at 77 A/m2, where the paper's order of the cells reverses and the model's does not; cause not established.
- **Closed forms.** One front costs 2.22 <!-- claim: front_flat --> times the minimum; a balance gives 31 drawn removals within 1.67 <!-- claim: removal_gap --> percentage points.
- **Printed numbers that need care.** Table III lists the NTP rate constants in reverse order (text, p. A534). The abstract's `0.74 kWh/m³` compares `63 %` removal with the minimum for `68 %`; for `63 %` it is 1.79 <!-- claim: excess_63 --> times the minimum.
- **Limits.** Model results at 700 mol/m3, 50 % water recovery, first cycle; conductivity and membrane salt flux are CHOSEN. Half that flux leaves 0.40 <!-- claim: inputs_left_salt --> of the difference at 1000 times the rate constants (page: 0.76 <!-- claim: gap_left_k1000 -->) but spoils the drawn removal (51 % <!-- claim: inputs_removal_salt -->). The page grid gives reaction losses up to 3.0 % <!-- claim: grid_error_reaction --> low. Thresholds were set with the values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (materials, potentials, the cell, the split and the closed forms), `test_model.py`, `data/` (each file with a provenance sidecar).
