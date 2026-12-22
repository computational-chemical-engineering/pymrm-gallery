# J3.10: Shah, Watt-Smith and Walsh (2008): a vanadium flow battery and what its vanadium balance allows

Shah, Watt-Smith and Walsh (2008) model a vanadium redox-flow battery: a transient two-dimensional cell with two porous electrodes, a membrane, current collectors and two electrolyte tanks. The page solves the cell with pymrm, derives a one-line vanadium balance for the discharge time, and tests the paper's statements on flow rate and porosity against it.

- **Structures:** `S4` (transient, tanks), `S6` (two space dimensions), `S7` (coupled domains), `S10` (algebraic charge balances)
- **Reference:** A. A. Shah, M. J. Watt-Smith and F. C. Walsh, Electrochim. Acta 53, 8087-8100 (2008), doi `10.1016/j.electacta.2008.05.067` (journal page = PDF page + 8086). The closed form for the discharge time is the page's own; Eq. 34 is the paper's.
- **Data:** Figs. 2, 3, 8, 9, 10 and 11, DIGITISED (tier 4): the measured voltages, and the paper's own model curves and contour maps; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In this model the current, the tanks and the pump set the charge time and the discharge time down to `0.6 V`. The vanadium balance gives that discharge time of the 2-D cell with a largest relative gap of 0.0083 <!-- claim: c3_max_gap -->. The flow-rate effect follows from it: started at the `5 %` state of charge of a table footnote, the cell meets the drawn discharge times at 1, 2 and 3 mL/s with a largest gap of 1.29 <!-- claim: c5_max_gap --> %; started from the concentrations of the table itself (`2.5 %`) the gaps are 2.50 <!-- claim: c5_table_min --> to 4.54 <!-- claim: c5_table_max --> %. The porosity effect does not follow: at one electrolyte volume Eq. 34 gives one charge time for every porosity, while the paper prints `2311`, `2017` and `1796 s` and its maps show nearly the same state of charge at the end of these charges.**

- **What this rests on.** The proton diffusivity in the electrolyte is not printed; the numbers above hold for the CHOSEN `1.4e-9 m2/s`. At zero the largest gap to the drawn times is 2.93 <!-- claim: c5_max_gap_dh0 --> % and the balance is within a relative 0.0157 <!-- claim: c3_max_gap_dh0 -->. For a discharge ended at `0.8 V` the balance is off by a relative 0.0898 <!-- claim: c3_max_gap_08V --> at worst, and kinetics and conductivity then change the discharge time by up to 0.937 <!-- claim: c20_time_ratio_08V --> of what the step from 1 to 2 mL/s does.
- **Porosity.** Divided by the V(III) that the current supplies in the printed time, the loss shown by the maps is 0.839 <!-- claim: c8_eps06 --> at porosity `0.6` and 1.091 <!-- claim: c8_eps08 --> at `0.8`. The page does not know how the times were computed.
- **Rate constant.** With the printed specific area, the maps contain a rate constant between 2.85 <!-- claim: c10_k_min --> and 3.07 <!-- claim: c10_k_max --> (in `1e-9 m/s`) in the negative electrode, where Table 4 prints `175`. Interchanging the two constants of the table moves the voltage by 3.8 <!-- claim: c13_max_dE --> mV at most between 60 and 3700 s, so the voltage does not show it.
- **Misprints and conflicts in the paper.**
  - Eq. 22 (p. 8091) prints log10 with the prefactor RT/F and c_IV/c_IV; the drawn rest voltage is close to the value with ln. Eq. 23 (p. 8091) pairs k1 with the positive electrode's potential.
  - The pump equation (p. 8093) multiplies the inlet velocity by the porosity, while the velocity of Eqs. 5 and 6 is superficial. Used literally it loses vanadium and gives a state of charge of 0.561 <!-- claim: c2_soc_literal --> instead of the printed `0.794`.
  - Table 2 (p. 8091) prints 27 of 1080 mol/m3 (`2.5 %`) and a footnote of `5 %`; the text (p. 8094) uses 1080 where `0.794` needs the 1053 of Table 2. Table 2 prints the water concentration ten times lower than Figs. 6 and 7 show it, and Table 3 the unit m for the volume.
- **Limits.** The 131 mV shift and k1 are the authors' fits to Fig. 2, so agreement with that figure tests nothing. No map of the positive electrode is printed. Water, pressure, migration and side reactions are left out; nothing here says that porosity is unimportant in a real cell.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`Case`, `FlowCell`, `Electrode1D`, the `solve_bvp` routes, the closed forms, the analysis of the maps and one study function per group of claims), `test_model.py`, `data/` (the six digitised files and the check values, each with a provenance sidecar).
