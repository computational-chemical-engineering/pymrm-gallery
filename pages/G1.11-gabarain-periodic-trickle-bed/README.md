# G1.11: Gabarain et al. (1997): a trickle bed with the liquid switched off, and a model that uses more vapour than the gas brings

On-off liquid feed of a small trickle bed in which alpha-methylstyrene is hydrogenated. The page rebuilds the authors' model of the pause, adds a balance on the gas along the bed, and compares both with the measured gains.

- **Structures:** `S4` (transient bed), `S7` (film, pores and gas coupled in every cell), `S1` (the printed model, one mixed cell in time)
- **Reference:** L. Gabarain, A. T. Castellari, J. Cechini, A. Tobolski and P. Haure, AIChE J. 43(1), 166-172 (1997), doi `10.1002/aic.690430119`, read in full from the page images (journal page = PDF page + 165). Also read, in part: Khadilkar et al. (2005), Ind. Eng. Chem. Res. 44, 6354-6370 (pp. 6354, 6355, 6363 and Table 8); the review of Silveston and Hanika (2002), Chem. Eng. Sci. 57, 3373-3385 (p. 3379); Haure et al. (1989), AIChE J. 35(9), 1437-1444 (pp. 1441, 1443, 1444 and Table 3). Castellari and Haure (1995), which describes the measurements, was not available.
- **Data:** Figs. 1, 3, 5, 6, 7A and 8, DIGITISED (tier 4). Figs. 1 and 3 and the series RN are measured; the series RNm1 and RNm2 and Figs. 7A and 8 are curves calculated by the authors. Vapour pressure and heat of vaporization from the NIST Chemistry WebBook. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When the liquid feed of a trickle bed (a column of catalyst pellets with liquid trickling down and gas flowing through) is switched off, the catalyst first uses up the liquid left in the bed; after that it can react no faster than the gas brings reactant vapour. Gabarain et al. (1997) measured that on-off feeding with pauses of `54 min` still makes 1.86 <!-- claim: measured_gain --> times the product of steady feeding at the same mean liquid flow, and offer as a possible explanation that the gas picks up vapour from wet beads above the catalyst, at `30 %` of saturation, a value they call conservative. Their model has no balance on that vapour: at `30 %` the gas brings about 0.4 <!-- claim: supply30_set1 --> of what steady feeding would make in the same time, while the dry bed on their curve makes about 1.6 <!-- claim: dry_rate_fig5 -->. With the balance, `30 %` gives 1.1 <!-- claim: gain30_low --> to 1.3 <!-- claim: gain30_high --> times the product of steady feeding, which is too little for this run; their explanation needs about as much vapour as gas saturated at `41 °C`, its inlet temperature, carries. The paper does not print the rate under steady feeding: it is recovered here from the authors' curves and taken to be the same at the two liquid flows of the experiments.**

If the steady rate of that run, which had a lower liquid flow, were 1.5 <!-- claim: flip_low --> to 1.8 <!-- claim: flip_high --> times lower than taken here, `30 %` would be enough; the product measured after short pauses speaks against that.

- **Warmer beads** would load the gas with more vapour. At `30 %` they would have to be at 62 <!-- claim: beads_need_low --> to 66 <!-- claim: beads_need_high --> °C.
- **With the liquid on for half the time or more,** all six <!-- claim: points_above_saturated --> measured points with a pause of `10 min` or more lie above the model, even with gas saturated at `41 °C`. The reason is not established.
- **When to end a pause.** In the model of this bed the best pause ends close to the time at which the liquid is used up, as the paper says. The bed is then near its hottest: the paper's text gives about `75 °C`, its Figs. 2 and 3 show peaks up to about `80 °C`, and it warns of hot spots. The model stays below that; do not judge the peak by it.
- **Limits.** One small bed, one gas flow, digitised figures. The paper does not print the steady rate, the transfer and heat loss coefficients, the heat capacity or the vapour pressure; all but the last are recovered from the authors' drawn curves. The balanced model dries the bed too slowly and fits the gains less well than the printed one.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the printed pause, the fit of the constants, the dry bed in closed form, the balanced bed solved by pymrm, a second route, and the functions for reuse), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
