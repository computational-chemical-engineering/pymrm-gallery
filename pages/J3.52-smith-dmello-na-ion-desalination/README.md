# J3.52: Smith and Dmello (2016): a sodium-ion desalination cell, and what a faster reaction would save

Smith and Dmello (2016) model a desalination cell with two equal electrodes that take up sodium, water flowing along both, and a membrane that blocks sodium. The page rebuilds the two-dimensional model from the paper and the authors' Comment, splits the cell voltage into its parts, and repeats the runs with faster reactions.

- **Structures:** `S4`, `S6`, `S7`, `S10`
- **Reference:** K. C. Smith and R. Dmello, J. Electrochem. Soc. 163(3), A530-A539 (2016), doi `10.1149/2.0761603jes`; the authors' Comment, doi `10.1149/2.0601610jes`, corrects four relations and is used here. K. C. Smith, Electrochim. Acta 230, 333 (2017), was read as a manuscript.
- **Data:** Tables II and III as printed; Figs. 2, 5, 7 and 8, DIGITISED model curves (tier 6, no measurements); independent check values; four offline variants of a second code; refined runs and other offline runs of `model.py`. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Smith and Dmello (2016) model a cell that desalts water with two sodium-ion battery electrodes. They name the slow reaction of NaTi2(PO4)3 as the cause of its high voltage loss, and report that a reaction ten times faster lowers that cell's energy by 9 %<!-- claim: table3_saved_NTP_pct -->, 0.15 <!-- claim: table3_saved_NTP --> kWh per m3 of desalinated water (1 mm electrodes, 51 A/m2, full energy recovery; Table III, with two interchanged rate constants put right, as the text on p. A534 requires). This page computes why it is not more: the potential of NaTi2(PO4)3 hardly changes with its sodium content, so a faster reaction narrows the zone of current moving from inlet to outlet, and more than half of the reaction loss removed at 1 mm and 51 A/m2 returns as ohmic drop and at the membrane. With 0.5 mm electrodes at the same current this step saves 28 % <!-- claim: thin_saved_pct --> in this model: half the particle surface makes the reaction loss larger, and the ohmic drop is smaller.**

- **Test of the cause** (1 mm, 51 A/m2). The potential of NaTi2(PO4)3 (NTP) is made eight times steeper; the cut-off voltage follows. A reaction 1000 times faster saves 86 % <!-- claim: saved_tilted --> of the reaction loss, against 37 % <!-- claim: saved_NTP --> with the paper's potential. With only the slope changed it is 75 % <!-- claim: saved_steep_oldcut -->, with only the cut-off voltage changed 44 % <!-- claim: saved_flat_newcut -->.
- **Against Na0.44MnO2 (NMO)**, at 1 mm and 51 A/m2 with full recovery: NTP needs 0.43 <!-- claim: refined_gap --> kWh/m3 more, 0.37 <!-- claim: refined_reaction_gap --> of it for the reaction. Without recovery it needs less (Fig. 5d). At 77 A/m2 NMO needs more than NTP in the paper, but not in the model, which is 17 % <!-- claim: fig5d_NMO_77 --> low for NMO there and up to 8 % <!-- claim: fig5d_NMO_low_max --> low at 6 to 26 A/m2; cause not established. Table III is met within 3.1 % <!-- claim: table3_worst -->.
- **In print:** the moving zone and "4-9%" (p. A534), the thickness for NMO (Fig. 6), the cost of gathered current (Smith 2017, manuscript pp. 14, 16-17). New here: the split of the voltage, a faster reaction in a thinner NTP cell, the test of the cause.
- **A printed number that needs care.** The abstract's `0.74 kWh/m³` at `63 %` removal is compared with the minimum for `68 %`; for `63 %` it is 1.79 <!-- claim: excess_63 --> times the minimum.
- **Limits.** Model results: 700 mol/m3, 50 % water recovery, first cycle. Conductivity and salt flux at the membrane are CHOSEN. The grid gives reaction losses up to 3.0 % <!-- claim: grid_error_reaction --> low. Thresholds were set with the values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (materials, potentials, the cell, the split and the closed forms), `test_model.py`, `data/` (each file with a provenance sidecar).
