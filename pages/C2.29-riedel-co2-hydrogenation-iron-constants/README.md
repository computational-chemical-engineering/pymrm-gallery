# C2.29: CO2 to hydrocarbons on iron (Riedel et al., 2001): how to read the printed rate constants

Riedel, Schaub, Jun and Lee measured how CO2 and hydrogen react to CO and hydrocarbons on a potassium-promoted iron catalyst and fitted three rate laws. The page puts the printed constants in a plug-flow bed, scores several readings of them on the paper's own curves, and compares them with a second set of constants, credited to the first author.

- **Structures:** `S2` (plug flow marched along the bed), `S3` (the bed with axial dispersion)
- **Reference:** T. Riedel, G. Schaub, K.-W. Jun and K.-W. Lee, Ind. Eng. Chem. Res. 40(5), 1355-1363 (2001), doi `10.1021/ie000084k` (journal page = PDF page + 1354). Second source: M. Iglesias González, dissertation, Karlsruhe 2015, doi `10.5445/IR/1000051662`, Table K.18 (p. 252).
- **Data:** Figs. 2, 3, 4 and 7, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The rate constants that Riedel and co-workers (2001) printed for making hydrocarbons from CO2 and hydrogen on a potassium-promoted iron catalyst do not, as printed, return the conversion curves of the same paper. At `300 °C` they do, in the paper's own balances (its Eqs. 12 to 14), once they are read in micromol instead of mol and the two constants that form hydrocarbons are multiplied by `3`: the longest plug-flow bed (`21.4` g s/cm³) then converts 49 <!-- claim: X_factor3_300 --> % of the CO2, close to the paper's own curve, against 39 <!-- claim: X_micromol_300 --> % with the micromol alone. Do not use the factor `3` at `330` or `360 °C`: there the longest bed would convert 9 <!-- claim: excess_factor3_330 --> and 15 <!-- claim: excess_factor3_360 --> points more than was measured, against 3 <!-- claim: excess_factor3_300 --> points at `300 °C`. Constants credited to the first author's dissertation, reprinted in a later thesis, are close to the changed ones at all three temperatures and overshoot in the same way. The cause of the difference is not established.**

- **At `300 °C`.** The rms distance to six curves of the paper (DIGITISED) is 0.98 <!-- claim: all_factor3 --> points with the factor and 9.1 <!-- claim: all_micromol --> without. The curves alone do not single out the factor: changing two other constants also works (1.5 <!-- claim: pair_all --> points). The paper's fit also varied the inlet flows; a change common to all runs does not replace the factor, and changes run by run, tested at two residence times, would lie far from the printed feed.
- **At `330` and `360 °C`.** Without the factor the longest bed converts 50.0 <!-- claim: X_micromol_330 --> and 60.6 <!-- claim: X_micromol_360 --> %. Measured were `51.8` and 55.9 <!-- claim: X_measured_360 --> %; the paper calculated `57.7` and 59.2 <!-- claim: X_drawn_360 --> % (DIGITISED; measured from its Fig. 2, calculated from the highest run of its Fig. 7, taken as the longest bed). At `330 °C` the factor is nearer to the paper's calculation, but further from the measurement.
- **Where a `3` could come from.** Rates counted per propane molecule (three carbon atoms) would give it, but at every temperature. The paper does not say it counted that way.
- **Second set of constants.** In its direct reaction the water constant is 60 <!-- claim: a_direct_thesis --> instead of 90 <!-- claim: a_direct_paper -->, and the rate constant at `330 °C`, printed `19.7e-9` mol/(s kg Pa), is read as 1.97e-9 <!-- claim: k_direct_330_read --> because its neighbours are `1.64e-9` and `2.45e-9`.
- **Direct reaction.** In the paper it "plays only a very minor role" (p. 1361). At `3.35 %` conversion `5.9` C % hydrocarbons were measured; with the factor the rate laws give 6.1 <!-- claim: S_no_direct --> C % without that route, which does not show that it is absent.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate laws, plug flow by two routes, the scores, the dispersed bed in pymrm, `rates` for reuse, and the studies that the break table reruns), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
