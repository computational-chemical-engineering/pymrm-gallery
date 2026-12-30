# C2.31: CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added

- **Structures:** `S7` (two streams in opposite directions, solved together)
- **Reference:** J. Gabrielsen, M. L. Michelsen, E. H. Stenby and G. M. Kontogeorgis, Ind. Eng. Chem. Res. 44, 3348-3354 (2005), doi `10.1021/ie048857i`. Also read: Hoff's thesis (NTNU, 2003), Tobiesen, Svendsen and Juliussen, AIChE J. 53, 846-865 (2007), Notz et al., Int. J. Greenhouse Gas Control 6, 84-112 (2012). Jou et al. (1995), Lee et al. (1976), Shen and Li (1992) and the article of Dugas and Rochelle (2011) were not consulted.
- **Data:** five sets of measured equilibria, four DIGITISED from figures and one from the NIST ThermoML archive; the curves and points of Figs. 1 to 3 of the paper (DIGITISED); 20 pilot runs as printed; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The formula of Gabrielsen et al. (2005) gives the CO2 pressure over a solution of MEA (monoethanolamine) in one step. It counts all CO2 as carbamate, so the loading it returns (mol CO2 per mol MEA) stays below `0.5`. **Near that limit the returned loading is lower than measured at the same pressure, and an absorber calculated with the formula then seems to need more solvent: for `12 kPa` CO2 over `30 wt%` MEA at `60 °C` the least solvent rate is 8 <!-- claim: excess_min_60 --> to 17 <!-- claim: excess_max_60 --> % higher than with four sets of measurements (one temperature in the column, solvent entering at a loading of `0.2` and leaving in equilibrium with the entering gas).** There the formula is inside its stated range of `0.02 to 0.48`. At `40 °C`, just outside it, the excess is 9 <!-- claim: excess_min_40 --> to 29 <!-- claim: excess_max_40 --> % with three sets; at `80 °C` it is gone for one of two sets. The authors name the reason for the largest deviations: carbamate that turns back into bicarbonate. Adding that reaction with one fitted constant brings the calculated loadings much closer to the measured ones above `0.48` (from 0.09 <!-- claim: rms_above_printed_all --> to 0.03 <!-- claim: rms_above_bicarbonate_all -->, root mean square) and makes those below it slightly worse. Choose one formula for the whole column: as printed if no loading exceeds about `0.45`, the version with bicarbonate everywhere if the rich end can go above it.

- **How sure.** An error of `0.01` in a loading moves the solvent ratio by 0.035 <!-- claim: ratio_per_001_40 --> to 0.038 <!-- claim: ratio_per_001_60 -->. The laboratories differ by as much as the formula is off.
- **Where it ends.** Over `3 to 16 kPa`, `40 to 60 °C` and lean loadings `0.15 to 0.25` the excess is there in 96 <!-- claim: flue_lab_above --> of `108` comparisons; the rest, down to 0.966 <!-- claim: flue_lab_min -->, are at `60 °C` and `3 to 4 kPa`.
- **Bicarbonate.** From `0.40` to `0.48` the error goes from 0.0146 <!-- claim: rms_in_printed_all --> to 0.0176 <!-- claim: rms_in_bicarbonate_all -->. The constant is apparent, about a third of the measured one. The gain is consistent with the authors' reason, no proof.
- **In a column** (3 transfer units, `40 °C`, `3 mol` MEA per mol CO2) the capture is 85.8 % <!-- claim: capture_printed_3 --> as printed, 93.6 % <!-- claim: capture_bicarbonate_3 --> with bicarbonate.
- **Text against figure.** On the direction of the misfit, p. 3351 and Fig. 3 point in opposite directions; the page follows the figure.
- **Limits.** Isothermal column, constant coefficient; `15 to 30 wt%` MEA, `25 to 120 °C`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both equilibrium forms, the fit, the absorber as a quadrature and in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the measured points, the figures of the paper, the pilot runs and the check values, each with a provenance sidecar).
