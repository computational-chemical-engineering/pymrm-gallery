# J1.20: N2 beside CO2 on zeolite 13X: the helium sweep of a desorption test as its flow meter

Zeolite 13X is a porous solid that takes up much CO2 and little N2, and serves to separate the two. Its *loading* is the amount of a gas that it holds, in mol per kg, measured on a small packed bed. In a *breakthrough* test a clean bed is fed with the mixture until the outlet equals the feed; in a *desorption* test the full bed is swept with a gas that is not held, here helium. The *selectivity* is the loading ratio CO2 to N2 divided by the ratio of their fractions in the gas.

- **Structures:** `S4`, `S5`, `S10`
- **Reference:** N. S. Wilkins and A. Rajendran, Adsorption 25, 115-133 (2019), doi `10.1007/s10450-018-00004-2` (journal page = PDF page + 114). The electronic supplement was not at hand. Hefti et al. (2015), with which the paper compares its loadings, was not read.
- **Data:** Tables 1 and 2 as printed; DIGITISED (tier 4) from vector figures: Fig. 4a, Fig. 5a (three times), the intervals of Fig. 6, Fig. 7; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When one gas is held much more strongly than the other, a breakthrough test weighs the weakly held gas badly: its loading is the small difference between what went in and what came out.** Wilkins and Rajendran (2019) explain this for CO2 and N2 on zeolite 13X and sweep the full bed with helium instead; with the loadings they print, all the N2 held beside CO2, spread over the time in which the CO2 fills the bed, is worth a flow of at most 1.2 <!-- claim: w_max_printed --> cm3/min (at `0 °C` and `1 atm`), and each of their flow controllers is good to `2`. If the gas that filled the bed contains helium, the ratio of N2 to helium at the outlet can stand in for the outlet flow meter, given the sweep flow, the gas volume of the bed with its pores and a model of the helium that stays in it. Read this way, their four curves with half helium give 1.1 <!-- claim: ratio_low_1 --> to 1.8 <!-- claim: ratio_high_2 --> times the printed N2 loading in the two runs with least CO2 and 0.5 <!-- claim: ratio_low_4 --> to 0.7 <!-- claim: ratio_high_3 --> times in the other two, inside the wide printed `95 %` intervals, though not for every reading of the pore volume, the delay and the flow that the paper leaves open. On three curves of N2 alone the same balance, corrected for a warm bed, reads 11 % <!-- claim: single_excess_min --> to 23 % <!-- claim: single_excess_max --> above the table, for a reason not established, so these numbers are a rough check of the table, not better values.

- **Credit.** The explanation and the remedy by desorption are the authors' (pp. 121 to 124); the factor 1/selectivity, the helium balance and the four loadings are the page's.
- **Loadings in mol/kg,** by CO2/N2 fraction: 0.0315 <!-- claim: q_low_1 --> to 0.0398 <!-- claim: q_high_1 --> (`0.05/0.45`), 0.0269 <!-- claim: q_low_2 --> to 0.0340 <!-- claim: q_high_2 --> (`0.10/0.40`), 0.0100 <!-- claim: q_low_3 --> to 0.0138 <!-- claim: q_high_3 --> (`0.25/0.25`) and 0.0039 <!-- claim: q_low_4 --> to 0.0055 <!-- claim: q_high_4 --> (`0.40/0.10`). Not confidence intervals: the lower ends take off the mean excess on N2 alone, as a delay or a factor on time.
- **Pore volume.** The ranges use the particle void fraction that the paper marks as assumed. With the internal pore volume of p. 118 added, the lower end of the third run falls to 0.47 <!-- claim: internal_low_3 --> times the printed loading, below its interval.
- **Sweep flow.** Read without a delay, the second run leaves its interval if the true flow is 7.1 % <!-- claim: flow_margin_2 --> above the printed one; the controllers are good to `4 %`.
- **Column.** The helium left in the bed takes 17 % <!-- claim: share_min --> to 32 % <!-- claim: share_max --> of the loading; without a column model the loading is known to 23 % <!-- claim: half_min --> to 38 % <!-- claim: half_max --> either way.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (isotherms, the column, the helium balance, two functions for reuse, and the studies of the page as functions of one configuration for the break table), `test_model.py`, `data/` (the tables, the digitised figures and the check values, each with a provenance sidecar).
