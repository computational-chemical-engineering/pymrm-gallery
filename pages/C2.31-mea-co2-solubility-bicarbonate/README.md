# C2.31: CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added

- **Structures:** `S7` (two streams in opposite directions, solved together)
- **Reference:** J. Gabrielsen, M. L. Michelsen, E. H. Stenby and G. M. Kontogeorgis, Ind. Eng. Chem. Res. 44, 3348-3354 (2005), doi `10.1021/ie048857i`. Also read: Hoff's thesis (NTNU, 2003), Tobiesen, Svendsen and Juliussen, AIChE J. 53, 846-865 (2007), Notz et al., Int. J. Greenhouse Gas Control 6, 84-112 (2012). Jou et al. (1995), Lee et al. (1976, J. Appl. Chem. Biotechnol. 26, 541, the article in Hoff's reference list; Gabrielsen et al. cite another, Can. J. Chem. Eng. 54, 214), Shen and Li (1992) and the article of Dugas and Rochelle (2011) were not consulted.
- **Data:** five sets of measured equilibria, four DIGITISED from figures and one from the NIST ThermoML archive; the curves and points of Figs. 1 to 3 of the paper (DIGITISED); 20 pilot runs as printed; check values from a second script with the same equations. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The formula of Gabrielsen et al. (2005) gives the CO2 pressure over a solution of MEA (monoethanolamine) in one step; it counts all CO2 as carbamate, so the loading it returns (mol CO2 per mol MEA) stays below `0.5`. **For `12 kPa` CO2 over `30 wt%` MEA at `60 °C` it returns a loading of 0.463 <!-- claim: theta_printed_60 -->, inside the authors' range of `0.02 to 0.48`, while four sets of measurements give 0.484 <!-- claim: meas_min_60 --> to 0.509 <!-- claim: meas_max_60 -->, at or just beyond the end of that range; an absorber calculated with the formula then seems to need 8 <!-- claim: excess_min_60 --> to 17 <!-- claim: excess_max_60 --> % more solvent than with those sets (one temperature in the column, solvent entering at a loading of `0.2` and leaving in equilibrium with the entering gas).** At `3 to 4 kPa` and the same temperature the difference is -3 <!-- claim: dilute_min_pct --> to +11 <!-- claim: dilute_max_pct --> %. The authors name the reason for their largest deviations, carbamate that turns back into bicarbonate; adding that reaction, with an equilibrium constant fitted here as a function of temperature (two numbers), brings the error of the loading above `0.48` from 0.09 <!-- claim: rms_above_printed_all --> down to 0.03 <!-- claim: rms_above_bicarbonate_all --> (root mean square), but between `0.40` and `0.48` the loading is then too high against four of five sets. Use one form for the whole column: as printed if neither form gives a loading above about `0.45` at the rich end, otherwise the version with bicarbonate, which can ask for up to 5 <!-- claim: rule_short_30 --> % too little solvent (`30 wt%`, `3 to 16 kPa`, `40 and 60 °C`).

- **How sure.** `0.01` in a loading moves the solvent ratio by 0.035 <!-- claim: ratio_per_001_40 --> to 0.038 <!-- claim: ratio_per_001_60 -->. At `60 °C` three of the four sets agree within 0.003 <!-- claim: spread_60 -->; Jou's are 0.022 <!-- claim: jou_above_60 --> higher, the set the authors chose as "the newest available source".
- **Other conditions.** At `40 °C` the excess is 9 <!-- claim: excess_min_40 --> to 29 <!-- claim: excess_max_40 --> % with three sets; at `80 °C` it is gone for one of two sets.
- **Bicarbonate.** From `0.40` to `0.48` the error goes from 0.0146 <!-- claim: rms_in_printed_all --> to 0.0176 <!-- claim: rms_in_bicarbonate_all -->, too high at 23 <!-- claim: high_count --> of 23 <!-- claim: high_n --> points of four sets.
- **The advice, tested** at `30 wt%`: the least solvent rate over that with the measured loading is 0.973 <!-- claim: adv30_printed_min --> to 1.321 <!-- claim: adv30_printed_max --> as printed, 0.931 <!-- claim: adv30_bic_min --> to 1.170 <!-- claim: adv30_bic_max --> with bicarbonate everywhere, 0.946 <!-- claim: adv30_rule_min --> to 1.170 <!-- claim: adv30_rule_max --> with the rule; keep a margin.

## Notes

- **Text against figure.** On the direction of the misfit, p. 3351 and Fig. 3 point in opposite directions; the page follows the figure.
- **Limits.** Isothermal column, constant coefficient; `15 to 30 wt%` MEA, `25 to 120 °C`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both equilibrium forms, the fit, the absorber as a quadrature and in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the measured points, the figures of the paper, the pilot runs and the check values, each with a provenance sidecar).
