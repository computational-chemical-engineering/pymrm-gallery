# C2.29: CO2 to hydrocarbons on iron (Riedel et al., 2001): how to read the printed rate constants

Riedel, Schaub, Jun and Lee measured how CO2 and hydrogen react to CO and hydrocarbons on a potassium-promoted iron catalyst and fitted three rate laws. The page puts the printed constants in a plug-flow bed, scores several readings of them on the paper's own curves, and compares them with a second set of constants, credited to the first author.

- **Structures:** `S2` (plug flow marched along the bed), `S3` (the bed with axial dispersion)
- **Reference:** T. Riedel, G. Schaub, K.-W. Jun and K.-W. Lee, Ind. Eng. Chem. Res. 40(5), 1355-1363 (2001), doi `10.1021/ie000084k` (journal page = PDF page + 1354). Second source: M. Iglesias González, dissertation, Karlsruhe 2015, doi `10.5445/IR/1000051662`, Table K.18 (p. 252).
- **Data:** Figs. 2, 3, 4 and 7, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The rate constants that Riedel and co-workers (2001) printed for making hydrocarbons from CO2 and hydrogen on a potassium-promoted iron catalyst do not, as printed, return the conversion curves of the same paper. At `300 °C` they do once they are read in micromol instead of mol and the two constants that form hydrocarbons are multiplied by `3`: the longest plug-flow bed then converts 49 <!-- claim: X_factor3_300 --> % of the CO2, close to the paper's own curve, against 39 <!-- claim: X_micromol_300 --> % with the micromol alone. Do not use the factor `3` at `330` or `360 °C`: there the longest bed would convert 9 <!-- claim: excess_factor3_330 --> and 15 <!-- claim: excess_factor3_360 --> points more than was measured, against 3 <!-- claim: excess_factor3_300 --> points at `300 °C`. Constants credited to the first author's dissertation, reprinted in a later thesis, are close to the changed ones at all three temperatures and overshoot in the same way. The cause of the difference is not established.**

- **Fit at `300 °C`.** The rms distance to six drawn curves (DIGITISED) is 0.98 <!-- claim: all_factor3 --> points with the factor, 9.1 <!-- claim: all_micromol --> without. Of ten constants refitted one at a time, only the Fischer-Tropsch constant brings every curve within `2.5` points, at 3.04 <!-- claim: single_ft --> times its value; another pair of constants also does (1.5 <!-- claim: pair_all --> points), so the curves alone do not single out the factor. A change of the inlet flows common to all runs does not replace the factor.
- **Higher temperatures.** The Fischer-Tropsch multiplier that returns the paper's value for the longest bed is 3.3 <!-- claim: ft_mult_300 -->, 2.2 <!-- claim: ft_mult_330 --> and 0.86 <!-- claim: ft_mult_360 --> at `300`, `330` and `360 °C`. At `330 °C` the factor `3` is nearer to it (2.9 <!-- claim: gap_330_factor3 --> above, against 7.7 <!-- claim: gap_330_micromol --> below without it) but above the measurement. Counting per propane molecule would give `3` at every temperature, so it is not the whole explanation; the paper does not say that it counted that way.
- **Second set of constants.** Its direct reaction has a water constant of 60 <!-- claim: a_direct_thesis --> instead of 90 <!-- claim: a_direct_paper -->, and a `330 °C` rate constant read as 1.97e-9 <!-- claim: k_direct_330_read -->, ten times smaller than printed.
- **Direct reaction.** The paper extrapolates the hydrocarbon selectivity to zero conversion, finds a positive value and adds a direct route, of "only a very minor role" (p. 1361). At `3.35 %` conversion it measured `5.9` C %; with the factor `3` the rate laws give 6.1 <!-- claim: S_no_direct --> C % there without that route.
- **Axial dispersion** would cost the longest bed 1.7 <!-- claim: loss_33 --> to 2.0 <!-- claim: loss_27 --> points at `300 °C` (an estimate for a bed of 27 to 33 cm inferred from the masses).
- **The unit** mol/(s·g·MPa) stands in Tables 3 and 4, on p. 1361 and in the Nomenclature.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate laws, plug flow by two routes, the scores, the dispersed bed in pymrm, `rates` for reuse, and the studies that the break table reruns), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
