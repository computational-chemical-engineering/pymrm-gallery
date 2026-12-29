# B3.13: Alkaline hydrolysis of PET: two rate constants a factor of 140 apart (Wan 2001; Kumar and Guria 2005)

Two papers print a surface rate constant for dissolving PET bottle flakes in hot KOH. The page puts both on one count of moles, compares what extra KOH brings in the two sets of runs, and tests with a model of a settled heap of flakes whether slow diffusion of KOH could hide a first-order surface reaction.

- **Structures:** `S1` (batch kinetics), `S12` (shrinking pieces), `S4` (transient diffusion of KOH)
- **Reference:** B.-Z. Wan, C.-Y. Kao and W.-H. Cheng, Ind. Eng. Chem. Res. 40(2), 509-514 (2001), doi `10.1021/ie0005304`; compared with S. Kumar and C. Guria, J. Macromol. Sci. A 42(3), 237-251 (2005), doi `10.1081/MA-200050346`.
- **Data:** Table 4 of Wan et al., transcribed (tier 2); Figs. 3, 5 and 6 of Kumar and Guria, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Two papers print a rate constant for dissolving PET bottle flakes in hot potassium hydroxide (KOH), and the two differ by a factor of about 140 <!-- claim: printed_tens -->. Nearly all of it is a way of counting: Kumar and Guria (2005) use a solid density in moles of whole polymer chains, Wan, Kao and Cheng (2001) count repeat units, and on one count a factor of 1 <!-- claim: ratio_radius --> to 4 <!-- claim: ratio_flake --> is left, which depends on the area given to the pieces. What the papers do not share is the effect of extra KOH: doubling it from `2` to `4 mol` per repeat unit shortens the same step in conversion by a factor of 2.6 <!-- claim: step_wan_3.3_20 --> in the data of Wan et al. and of 1.15 <!-- claim: step_kumar_3.3_20 --> in those of Kumar and Guria. A heap of flakes in still liquid does not explain the small effect: with a first-order surface reaction, slow diffusion makes extra KOH count for more, not less. Before paying for more KOH, run two charges in your own reactor.**

- **Conditions.** Constants at `120 °C`, `4 mol` KOH per unit and Kumar and Guria's lambda for it; step from `3.3` to `20 %` conversion, at `120 °C` (Wan) and `130 °C`.
- **Count.** `52.34 mol/m³` is the mass density over the molar mass of a chain; per repeat unit the density and the constant are 137.9 <!-- claim: factor --> times larger.
- **KOH.** A power of 0.24 <!-- claim: power_kumar_flat --> to 0.28 <!-- claim: power_kumar_sphere --> describes the runs of Kumar and Guria, 1.23 <!-- claim: power_wan_flat --> to 1.25 <!-- claim: power_wan_sphere --> those of Wan between runs. The authors call the effect "marked" (p. 245); their lambda carries it. The cause of the difference is not established.
- **Heap (own model, CHOSEN inputs).** A first-order reaction gives a factor of 2.14 <!-- claim: mixed_ratio --> for that step in a mixed vessel and up to 2.88 <!-- claim: heap_ratio_max --> in the four heaps.
- **Spread.** This step took 0.62 <!-- claim: hours_wan --> h in Wan et al. and 2.62 <!-- claim: hours_kumar --> h in Kumar and Guria at equal charge (`4 mol`) and `120 °C`.
- **In print.** Kumar and Guria's Fig. 6 legend has `303 K` where the text has `393 K`. Their four constants give `3471 K` where `3537.7 K` is printed. Wan's Table 5 gives `69 kJ/mol`, as printed, but not the pre-factor `419 L/min/cm²`.
- **Limits.** Kumar and Guria's points are digitised. We found no statement there on stirring inside the autoclave, the thickness of the pieces or what the molar density counts.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, the heap in pymrm, the second route, three functions to take away), `test_model.py`, `data/`.
