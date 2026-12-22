# E2.10: Deshmukh et al. (2005): what a staged feed does in a membrane-assisted fluidised bed for methanol oxidation

Deshmukh, Laverman, van Sint Annaland and Kuipers feed part of the gas of a bubbling fluidised bed through membranes and oxidise methanol to formaldehyde in it. The page solves their printed two-phase model (20 bubble tanks, 5 emulsion tanks, eight species, gas made by reaction) as one coupled pymrm system, compares it with the paper's drawn curves and measured points (digitised), and separates what the staged feed does from what the smaller bubbles do.

- **Structures:** `S7` (two phases with exchange)
- **Reference:** S. A. R. K. Deshmukh, J. A. Laverman, M. van Sint Annaland and J. A. M. Kuipers, Ind. Eng. Chem. Res. 44(16), 5966-5976 (2005), doi `10.1021/ie049092h` (part 2; journal page = PDF page + 5965). The closures are from part 1, by the same authors with A. H. G. Cents, 5955-5965, doi `10.1021/ie049102e`. The thesis cited for the kinetics (Deshmukh, Twente, 2004) was not consulted.
- **Data:** Figs. 5 and 8 to 11 of part 2, DIGITISED (tier 4); Table 2 as printed; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the printed model, at the fixed total feed `17/9 % CH3OH/O2`, with `40 %` of the gas staged and one bubble size, staging nitrogen raises the formaldehyde yield by 1.2 <!-- claim: c4_n2_min --> to 5.1 <!-- claim: gain_n2_max --> points over nine conditions. Staging oxygen lowers it, the more the larger its share. The gain changes sign at an oxygen mole fraction of 0.039 <!-- claim: xm_even_min --> to 0.113 <!-- claim: xm_even_max --> in the membrane gas, and air changes the yield by -14.9 <!-- claim: c5_air_max --> to -20.6 <!-- claim: gain_air_min --> points, because the lower emulsion runs out of oxygen. The gain that the paper reports goes with smaller bubbles: its fitted step in the bubble diameter factor from `0.9` to `0.8` is worth 1.3 <!-- claim: step_Y_min --> to 2.8 <!-- claim: step_Y_max --> points of yield. The paper does not print the oxygen fraction of the membrane gas. The authors stage the oxygen for safety (p. 5966): the nitrogen case puts 15 <!-- claim: feed_o2_n2 --> % oxygen with 28 <!-- claim: feed_ch3oh_n2 --> % methanol at the distributor, the kind of mixture they want to avoid.**

This is a statement about the printed model and not about the reactor. The experiments report a gain in low beds, and none of them separates staging the gas from staging the oxygen.

- **The cause, by removing one candidate at a time.** Without formation of dimethyl ether a fraction 0.88 <!-- claim: cause_no_dme_min --> to 0.91 <!-- claim: cause_no_dme_max --> of the loss with air stays; with rates that do not depend on oxygen while more than a trace is left, 0.97 <!-- claim: cause_no_order_min --> to 1.07 <!-- claim: cause_no_order_max -->. If the reactions consumed no oxygen, air would gain 0.39 <!-- claim: cause_no_use_min --> to 3.11 <!-- claim: cause_no_use_max --> points.
- **It does not rest on the bubble closures, but its size does.** One gas phase without bubbles gives 0.44 <!-- claim: one_n2 --> points with nitrogen and -8.8 <!-- claim: one_air --> with air. The signs for nitrogen and air hold under all sixteen readings of the unprinted steps (worst cases 0.26 <!-- claim: c4_worst --> and -9.6 <!-- claim: c5_worst --> points).
- **Nitrogen helps through the composition.** Moving `40 %` of the feed to the membranes at unchanged composition changes the yield by -2.5 <!-- claim: split_place_min --> to 1.8 <!-- claim: split_place_max --> points; the richer distributor gas adds 3.3 <!-- claim: split_comp_min --> to 4.0 <!-- claim: split_comp_max -->.
- **The paper's fitted factors follow from its own curves** (DIGITISED): 0.890 <!-- claim: c10_f0 --> and 0.828 <!-- claim: c10_f40 -->, with an inferred bed height. In the page's model the step that the measurements need is -0.05 <!-- claim: refit_step_9 --> for a membrane gas with `9 %` oxygen and -0.31 <!-- claim: refit_step_21 --> for air.
- **Not reproduced by the printed constants** with any of the sixteen readings: the CO selectivity drawn in Fig. 11a (2.32 <!-- claim: c13_ratio_min --> to 2.85 <!-- claim: c13_ratio_max --> times the computed one). The plug-flow curve of Fig. 10a is missed by 4.7 <!-- claim: c12_rms --> points (rms) at the best catalyst-to-flow ratio.
- **Misprints and inconsistencies.**
  - Part 2, Table 2, row 40/40/20 (p. 5970): selectivity times conversion misses the printed yield by 0.53 <!-- claim: c15_row6 --> points; the other rows close. A selectivity of 90.85 <!-- claim: t2_S_from_Y --> repairs the row.
  - Part 1, Table 2 (p. 5962): the exponents of the bubble flow and of the bed expansion are not dimensionless, and the inlet bubble flow differs from the one in Table 1 (p. 5961) and in part 2.
  - Part 2 (DIGITISED): the model is drawn with conversions 2.2 <!-- claim: c14_gap_3 --> to 3.5 <!-- claim: c14_gap_1 --> points apart for the same condition in two figures, at three conditions.
  - Part 2, p. 5967: 10 times the minimum fluidisation velocity at room temperature is called 18 times at reactor temperature. The printed correlation gives 32 <!-- claim: c17_u_ratio -->.
- **Limits.** The size of the loss holds for feeds near the stoichiometric ratio; with more oxygen per methanol the richest membrane gas can still gain. Gas properties and particle size are CHOSEN, and the velocity is inferred from the time axis of Fig. 10.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (kinetics, closures, the coupled system `Bed`, the marched tanks, the plug-flow limit, the one-phase reactor and the studies, which take their defects as arguments), `test_model.py`, `data/` (six digitised data sets and the check values, each with a provenance sidecar).
