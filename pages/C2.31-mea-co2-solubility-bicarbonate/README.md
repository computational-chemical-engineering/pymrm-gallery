# C2.31: CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added

- **Structures:** `S7` (two streams in opposite directions, solved together)
- **Reference:** J. Gabrielsen, M. L. Michelsen, E. H. Stenby and G. M. Kontogeorgis, Ind. Eng. Chem. Res. 44, 3348-3354 (2005), doi `10.1021/ie048857i`. Also read: Hoff's thesis (NTNU, 2003), Tobiesen, Svendsen and Juliussen, AIChE J. 53, 846-865 (2007), Notz et al., Int. J. Greenhouse Gas Control 6, 84-112 (2012). Jou et al. (1995), Lee et al. (1976, J. Appl. Chem. Biotechnol. 26, 541, the article in Hoff's reference list; Gabrielsen et al. cite another, Can. J. Chem. Eng. 54, 214), Shen and Li (1992) and the article of Dugas and Rochelle (2011) were not consulted.
- **Data:** five sets of measured equilibria, four DIGITISED from figures and one from the NIST ThermoML archive; the curves and points of Figs. 1 to 3 of the paper (DIGITISED); 20 pilot runs as printed; check values from a second script with the same equations. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The formula of Gabrielsen et al. (2005) links the CO2 pressure over a solution of MEA (monoethanolamine) to its loading (mol CO2 per mol MEA). It counts all CO2 as carbamate, so the loading stays below `0.5`. **For `12 kPa` CO2 over `30 wt%` MEA at `60 °C` it returns 0.463 <!-- claim: theta_printed_60 -->, inside the authors' range of `0.02 to 0.48`, while four sets of measurements give 0.484 <!-- claim: meas_min_60 --> to 0.509 <!-- claim: meas_max_60 -->, at or just above its end. An absorber calculated with the formula seems to need 8 <!-- claim: excess_min_60 --> to 9 <!-- claim: excess_inhouse_60 --> % more solvent than with three of the sets and 17 <!-- claim: excess_max_60 --> % more than with the fourth, that of Jou et al., which the authors used in their fit (one temperature, solvent entering at a loading of `0.2` and leaving in equilibrium with the entering gas).**

The authors write that their largest deviations "can be explained by carbamate reversion to bicarbonate". Adding that reaction, with one equilibrium constant fitted here (two numbers), lowers the error of the loading above `0.48` from 0.09 <!-- claim: rms_above_printed_all --> to 0.03 <!-- claim: rms_above_bicarbonate_all --> (root mean square). Between `0.40` and `0.48` the loading is then too high against four of five sets (at 23 <!-- claim: high_count --> of 23 <!-- claim: high_n --> points of four sets), which means too little solvent.

**What to use.** One form for the whole column. Calculate the loading in equilibrium with the entering gas in both forms: if neither is above about `0.45`, take the formula as printed, otherwise the version with bicarbonate. At `40 and 60 °C` and `3 to 16 kPa` this asks for up to 5 <!-- claim: rule_short_30 --> % too little solvent at `30 wt%`, 9 <!-- claim: rule_short_15 --> % too little at `15 wt%`, and against Jou up to 17 <!-- claim: rule_over_30 --> % too much. At `80 °C` and `3 to 5 kPa` it asks for 5 <!-- claim: adv80_short_min --> to 13 <!-- claim: adv80_short_max --> % too little against three sets. Add a margin.

- **Dilute gas.** At `60 °C` and `3 to 4 kPa` the printed formula asks for -3 <!-- claim: dilute_min_pct --> to +11 <!-- claim: dilute_max_pct --> % solvent against the sets (negative: too little).
- **Colder.** At `40 °C` and `12 kPa` the printed formula asks for 9 <!-- claim: excess_min_40 --> to 29 <!-- claim: excess_max_40 --> % more.
- **How sure.** An error of `0.01` in a measured loading changes the solvent ratio by 0.035 <!-- claim: ratio_per_001_40 --> to 0.038 <!-- claim: ratio_per_001_60 -->. At `60 °C` three sets agree within 0.003 <!-- claim: spread_60 -->; Jou's loadings are 0.022 <!-- claim: jou_above_60 --> higher.

## Notes

- **Text against figure.** On the direction of the misfit, p. 3351 and Fig. 3 disagree; the page follows the figure.
- **Limits.** Isothermal column, constant coefficient. The functions accept `15 to 30 wt%` MEA and `25 to 120 °C`, but the advice was tested at `40 to 80 °C` only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both equilibrium forms, the fit, the absorber as a quadrature and in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the measured points, the figures of the paper, the pilot runs and the check values, each with a provenance sidecar).
