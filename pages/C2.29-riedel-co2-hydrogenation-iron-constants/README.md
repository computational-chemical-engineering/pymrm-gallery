# C2.29: CO2 to hydrocarbons on iron (Riedel et al., 2001): how to read the printed rate constants

Riedel, Schaub, Jun and Lee measured how CO2 and hydrogen react to CO and hydrocarbons on a potassium-promoted iron catalyst and fitted three rate laws. The page puts the printed constants in a plug-flow bed, scores several readings of them on the paper's own curves, and compares them with a second printing.

- **Structures:** `S2` (plug flow marched along the bed), `S3` (the bed with axial dispersion)
- **Reference:** T. Riedel, G. Schaub, K.-W. Jun and K.-W. Lee, Ind. Eng. Chem. Res. 40(5), 1355-1363 (2001), doi `10.1021/ie000084k` (journal page = PDF page + 1354). Second source: M. Iglesias González, dissertation, Karlsruhe 2015, doi `10.5445/IR/1000051662`, Table K.18 (p. 252).
- **Data:** Figs. 2, 3, 4 and 7, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Riedel and co-workers (2001) fitted rate constants for making hydrocarbons from CO2 and hydrogen on a potassium-promoted iron catalyst, and drew the conversions that these constants give in a plug-flow bed. To get their curves for `300 °C`, read the constants in micromol instead of mol, and multiply the two constants that form hydrocarbons by `3`. With both changes the model converts 49 <!-- claim: X_factor3_300 --> % of the CO2 at the longest residence time, close to the end of the paper's own curve; with the micromol alone it converts 39 <!-- claim: X_micromol_300 --> %. Constants from the first author's dissertation, reprinted in a later thesis, contain both changes. Do not carry them to `360 °C`: there the longest bed would convert 71 <!-- claim: X_factor3_360 --> %, but about 55 <!-- claim: X_measured7_360 --> % was measured, and the paper's own calculated values are close to those without the factor `3`.**

- **Fit (DIGITISED curves, `300 °C`).** Over six drawn curves the rms distance is 0.98 <!-- claim: all_factor3 --> points with the factor and 9.1 <!-- claim: all_micromol --> without. Of 11 constants refitted alone, only the Fischer-Tropsch constant works, times 3.04 <!-- claim: single_ft -->. The figures do not show whether the factor also belongs on the direct reaction, or that it is exactly `3`.
- **Why `3`?** The paper defines a rate per formula unit (Eq. 9, Fig. 5), but its balances count one carbon atom (Eqs. 13, 14). That would be the same factor at every temperature. The paper's own values for the longest bed ask for 3.3 <!-- claim: ft_mult_300 -->, 2.2 <!-- claim: ft_mult_330 --> and 0.86 <!-- claim: ft_mult_360 --> at `300`, `330` and `360 °C`. Cause not established.
- **Direct reaction.** Without it the rate laws give 6.1 <!-- claim: S_no_direct --> C % hydrocarbons at `3.35 %` conversion, where the paper measured `5.9`. This agrees with the paper's "very minor role".
- **Axial dispersion** (the page's estimate) lowers the conversion of the longest bed by 1.7 <!-- claim: loss_33 --> to 2.0 <!-- claim: loss_27 --> points at `300 °C`.
- **Printed details.** The unit mol/(s·g·MPa) stands in Table 4, on p. 1361 and in the Nomenclature. The printed bed length of `8-15 cm` cannot hold the largest charge at the printed dilution. In Table K.18 one value, `19.7e-9`, is read as `1.97e-9`.
- **Not claimed:** which reading is right at `360 °C`, or that the authors worked in micromol. None of the texts read for this page mentions the difference.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate laws, plug flow by two routes, the scores, the dispersed bed in pymrm, `rates` for reuse, and the studies that the break table reruns), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
