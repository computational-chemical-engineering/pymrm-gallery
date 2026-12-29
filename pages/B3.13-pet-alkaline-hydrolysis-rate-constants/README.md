# B3.13: Alkaline hydrolysis of PET: two rate constants a factor of 140 apart at 120 °C (Wan 2001; Kumar and Guria 2005)

Two papers print a surface rate constant for dissolving PET bottle flakes in hot KOH. The page puts both on one count of moles, compares what extra KOH and what `20 °C` more bring in the two sets of runs, and tests with a model of a settled heap of flakes whether slow diffusion of KOH could hide a first-order surface reaction.

- **Structures:** `S1` (batch kinetics), `S12` (shrinking pieces), `S4` (transient diffusion of KOH)
- **Reference:** B.-Z. Wan, C.-Y. Kao and W.-H. Cheng, Ind. Eng. Chem. Res. 40(2), 509-514 (2001), doi `10.1021/ie0005304`; compared with S. Kumar and C. Guria, J. Macromol. Sci. A 42(3), 237-251 (2005), doi `10.1081/MA-200050346`.
- **Data:** Table 4 of Wan et al., transcribed (tier 2); Figs. 3, 5 and 6 of Kumar and Guria, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Two papers print a rate constant for dissolving PET bottle flakes in hot potassium hydroxide (KOH); at `120 °C` and `4 mol` KOH per repeat unit they differ by a factor of about 140 <!-- claim: printed_tens -->, with Kumar and Guria's factor λ for the KOH at the surface included (178 <!-- claim: against_k --> without it). Nearly all of it is a way of counting: Kumar and Guria (2005) use a solid density in moles of whole polymer chains, Wan, Kao and Cheng (2001) count repeat units, and with repeat units in both a factor of about 1 <!-- claim: ratio_radius --> to 4 <!-- claim: ratio_flake --> is left, in three readings of the area of the pieces. Extra KOH acts differently in the two sets of runs: `4` in place of `2 mol` per unit in the same liquid makes the step from `3.3` to `20 %` dissolved 2.6 <!-- claim: step_wan_3.3_20 --> times shorter in Wan et al. (`120 °C`) and 1.15 <!-- claim: step_kumar_3.3_20 --> times in Kumar and Guria (`130 °C`). Slow diffusion of KOH into a settled heap of flakes does not explain the small effect: with a first-order surface reaction it makes extra KOH count for more over this step, not less. Before paying for more KOH, run the same amount of flakes in the same volume at two KOH concentrations, at your temperature and stirring, up to the conversion you need.**

- **The count.** Kumar and Guria call it "the molar density of PET particles"; we found no statement of which moles it counts. It equals the mass density divided by the molar mass of a chain; their text defines `N_A` in repeat units (p. 240).
- **The area.** The "4" assumes Wan's flake thickness, `0.39 mm`, for Kumar and Guria's pieces; at `0.25 mm`: 4.9 <!-- claim: ratio_flake_thin -->.
- **KOH.** Kumar and Guria print the recipe for `4 mol` only; the same liquid for the others is read from Fig. 10. They call the effect "marked" (p. 245) and describe it with λ: KOH at the surface up to 4.7 <!-- claim: lambda_max --> times that in the liquid. Why the runs differ is not established. Full conversion uses `2 mol` KOH per unit.
- **Temperature.** `20 °C` more raises the constant 2.50 <!-- claim: wan_T_factor --> times in Wan et al. (from `120 °C`) and 1.43 <!-- claim: kumar_T_points --> times in Kumar and Guria (from `110 °C`; 1.58 <!-- claim: kumar_T_fit --> by their line); at `130 °C` the 140 becomes 190 <!-- claim: ratio130_printed -->.
- **Heap.** Neither paper says that the pieces lay in a heap; its inputs are CHOSEN. Over this step a first-order reaction gives 2.14 <!-- claim: mixed_ratio --> in a mixed vessel and up to 2.88 <!-- claim: heap_ratio_max --> in four heaps.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, the heap in pymrm, the second route, three functions to take away), `test_model.py`, `data/`.
