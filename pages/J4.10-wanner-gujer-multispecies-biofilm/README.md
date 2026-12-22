# J4.10: Wanner and Gujer (1986): a multispecies biofilm that grows, is sheared and sloughs

Heterotrophs and autotrophs grow in one biofilm and compete for oxygen and for space, while the film surface moves by growth, shear or sloughing. The page rebuilds the model of Wanner and Gujer (1986) from the printed equations and program listing on a grid that moves with the surface, compares it with the printed program output, and tests the paper's sentences on converged solutions. The paper contains no measurement: every comparison is computation against computation.

- **Structures:** `S12` (moving film surface), `S4` (transient, one space dimension), `S5` (biomass carried without diffusion)
- **Reference:** O. Wanner and W. Gujer, Biotechnol. Bioeng. 28, 314-328 (1986), doi `10.1002/bit.260280304` (journal page = PDF page + 313). The closed forms, the terminal wave, the time scale at the support and the 15-node readings are the page's own.
- **Data:** Table VI (program output, read from the page image), Fig. 6a-e (DIGITISED model curves) and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The printed program output follows from the printed model. Both blocks of Table VI come back with every row within `1 %` of its largest entry, the three 10-day fluxes of the sheared film in every printed digit, and the printed `56 %` of the mixed reactor as 55.59 <!-- claim: c15_share --> %. The table's surface flux of organics, `2.412 g/(m2 d)` against a converged 2.4091 <!-- claim: c3_J1 -->, is what five-point formulas on its `15` nodes give. Two sentences do not follow from the model. Growth is not exponential for three days: at `3 d` the relative rate is 0.7683 <!-- claim: c11_rate_3d --> 1/d, about half of that of a film without gradients. The turnover of the autotrophs is largest 433.2 <!-- claim: c12_depth_um --> µm below the surface, not "about 350 µm", and the paper's own table is largest at its 387.5 <!-- claim: c12_printed_peak_um --> µm position. The "finally constant" rate does follow, and it is 65.37 <!-- claim: c13_U --> µm/d; the ten days shown end at 118.56 <!-- claim: c13_uL10 --> µm/d. The sheared film has its final thickness within `1 %` after 10 days, but the support has a time scale of the order of `10^4 d`.**

- **Measures.** The end of the exponential phase depends on a CHOSEN measure: the relative rate falls below `95`, `90` and `80 %` of the uniform-film rate at 1.798 <!-- claim: c11_t95 -->, 2.067 <!-- claim: c11_t90 --> and 2.378 <!-- claim: c11_t80 --> d. If turnover is read as growth without decay and inactivation, its maximum lies at 438.6 <!-- claim: c12_gross_um --> µm.
- **Approach to the constant rate.** On the computed range from `50` to `150 d` the excess over the terminal rate falls roughly as 1/t; at `150 d` it is 0.0249 <!-- claim: c13_excess_150 --> of the terminal rate.
- **Small margins.** The 10-day ammonium flux 2.1447 <!-- claim: c5_ammonium --> rounds to the printed `2.14` with about `0.0003` to spare. The `56 %` would become `55 %` with a sublayer about half a micrometre thicker than the printed `20 µm`.
- **Not explained.** The largest deviations from Table VI are 8.4 <!-- claim: c3_units1 --> units of the last digit in case 1 and 9.5 <!-- claim: c3_units4 --> in case 4. Of the 15-node readings, the one closest to case 1 (2.1 <!-- claim: c4_units_case1 --> units) is not the one closest to case 4 (5.5 <!-- claim: c4_units_case4 --> units). In case 5 the model lies above the drawn thickness at all digitised times from `3 d` on. No cause is named.
- **Entries in the paper to know about.** Appendix B (p. 327) calls the program output "Table V"; it is in Table VI. Table VI prints a negative oxygen concentration (`-0.001 g/m3`) at the support in case 1.
- **Limits.** The page does not say how a real biofilm behaves, which difference formula the original program used, or that the steady film is unique.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the film on the moving grid, its Jacobian, the BDF2 march, the closed forms, the terminal wave, the 15-node readings, and the studies for the break table), `test_model.py`, `data/` (Table VI, the digitised Fig. 6 and the check values, each with a provenance sidecar).
