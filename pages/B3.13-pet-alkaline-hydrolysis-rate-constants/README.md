# B3.13: Alkaline hydrolysis of PET: two rate constants a factor of 140 apart at 120 °C (Wan 2001; Kumar and Guria 2005)

Two papers print a surface rate constant for dissolving PET bottle flakes in hot KOH. The page puts both on one count of moles, compares what extra KOH and what `20 °C` more bring in the two sets of runs, and tests with a model of a settled heap of flakes whether slow diffusion of KOH could hide a first-order surface reaction.

- **Structures:** `S1` (batch kinetics), `S12` (shrinking pieces), `S4` (transient diffusion of KOH)
- **Reference:** B.-Z. Wan, C.-Y. Kao and W.-H. Cheng, Ind. Eng. Chem. Res. 40(2), 509-514 (2001), doi `10.1021/ie0005304`; compared with S. Kumar and C. Guria, J. Macromol. Sci. A 42(3), 237-251 (2005), doi `10.1081/MA-200050346`.
- **Data:** Table 4 of Wan et al., transcribed (tier 2); Figs. 3, 5 and 6 of Kumar and Guria, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Two papers print a rate constant for dissolving PET bottle flakes in hot potassium hydroxide (KOH); at `120 °C` the two differ by a factor of about 140 <!-- claim: printed_tens -->. Nearly all of it is a way of counting: Kumar and Guria (2005) use a solid density in moles of whole polymer chains, Wan, Kao and Cheng (2001) count repeat units, and with repeat units in both a factor of about 1 <!-- claim: ratio_radius --> to 4 <!-- claim: ratio_flake --> is left, in three readings of the area of the pieces. Extra KOH acts differently in the two sets of runs: twice the KOH in the same liquid makes the step from `3.3` to `20 %` dissolved 2.6 <!-- claim: step_wan_3.3_20 --> times shorter in Wan et al. and 1.15 <!-- claim: step_kumar_3.3_20 --> times in Kumar and Guria. Slow diffusion of KOH into a settled heap of flakes does not explain the small effect: with a first-order surface reaction it makes extra KOH count for more over this step, not less. Before paying for more KOH, run the same amount of flakes in the same volume at two KOH concentrations, up to the conversion you need.**

- **Conditions.** Constants at `120 °C`, `4 mol` KOH per unit; step `3.3` to `20 %`, at `120 °C` (Wan) and `130 °C`. The "4" takes Wan's flake thickness, `0.39 mm`, for Kumar and Guria's pieces (none printed); at `0.25 mm` it is 4.9 <!-- claim: ratio_flake_thin -->.
- **KOH.** Powers of 0.24 <!-- claim: power_kumar_flat --> to 0.28 <!-- claim: power_kumar_sphere --> describe Kumar and Guria's runs, 1.23 <!-- claim: power_wan_flat --> to 1.25 <!-- claim: power_wan_sphere --> Wan's. At one KOH concentration the rate ratio is 0.44 <!-- claim: same_C_870_radius --> to 5.6 <!-- claim: same_C_3100_flake --> over the three areas. Kumar and Guria ascribe the effect to KOH being up to 4.7 <!-- claim: lambda_max --> times more concentrated at the surface than in the liquid when the solution is dilute (pp. 245, 249), and say Wan's model does not apply at low KOH (p. 238). The cause of the difference is not established.
- **Temperature.** `20 °C` more raises the printed constant 2.50 <!-- claim: wan_T_factor --> times in Wan et al. and 1.43 <!-- claim: kumar_T_points --> times in Kumar and Guria, so the factor of 140 <!-- claim: printed_tens --> is 190 <!-- claim: ratio130_printed --> at `130 °C`.
- **Heap (CHOSEN inputs).** Over that step a first-order reaction gives 2.14 <!-- claim: mixed_ratio --> in a mixed vessel and up to 2.88 <!-- claim: heap_ratio_max --> in four heaps.
- **Spread.** The step took 0.62 <!-- claim: hours_wan --> h in Wan et al. (3.47 <!-- claim: koh_conc_wan_4 --> mol/L KOH) and 2.62 <!-- claim: hours_kumar --> h in Kumar and Guria (2.08 <!-- claim: koh_conc_kumar_4 --> mol/L).
- **In print.** Kumar and Guria's Fig. 6 legend has `303 K` where the text and Fig. 11 have `393 K`.
- **Limits.** Kumar and Guria's points are digitised.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, the heap in pymrm, the second route, three functions to take away), `test_model.py`, `data/`.
