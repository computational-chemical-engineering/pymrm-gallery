# G1.11: Gabarain et al. (1997): a trickle bed with the liquid switched off, and more vapour than the gas brings

On-off liquid feed of a small trickle bed in which alpha-methylstyrene is hydrogenated. The page rebuilds the authors' model of the pause, adds a balance on the gas along the bed, and compares both with the measured gains.

- **Structures:** `S4` (transient bed), `S7` (film, pores and gas coupled in every cell), `S1` (the printed model, one mixed cell in time)
- **Reference:** L. Gabarain, A. T. Castellari, J. Cechini, A. Tobolski and P. Haure, AIChE J. 43(1), 166-172 (1997), doi `10.1002/aic.690430119`, read in full from the page images (journal page = PDF page + 165). Also read, in part: Khadilkar et al. (2005), Ind. Eng. Chem. Res. 44, 6354-6370 (pp. 6354, 6355, 6363 and Table 8); the review of Silveston and Hanika (2002), Chem. Eng. Sci. 57, 3373-3385 (p. 3379); Haure et al. (1989), AIChE J. 35(9), 1437-1444 (p. 1443). Castellari and Haure (1995), which describes the measurements, was not available.
- **Data:** Figs. 1, 3, 5, 6, 7A and 8, DIGITISED (tier 4). Figs. 1 and 3 and the series RN are measured; the series RNm1 and RNm2 and Figs. 7A and 8 are curves calculated by the authors. Vapour pressure and heat of vaporization from the NIST Chemistry WebBook. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Once its liquid is used up, a trickle bed with the liquid feed switched off can react no faster than the gas brings reactant vapour: gas flow times saturation concentration times the degree of saturation. If that is less than the steady rate, each further minute of pause makes less product than a minute of steady operation at the same mean liquid flow. Gabarain et al. (1997) explain the gain that they measured at long pauses by vapour from wet beads above their catalyst, at a "conservative" `30 %` of saturation; at their gas flow that is about 0.4 <!-- claim: supply30_set1 --> of the steady rate, but their model has no balance on the gas, and its curves run the dry bed at about 1.6 <!-- claim: dry_rate_fig5 --> steady rates. With the balance, `30 %` gives a gain of 1.1 <!-- claim: gain30_low --> to 1.3 <!-- claim: gain30_high --> at a split of `0.1` and a period of `60 min`, against 2.15 <!-- claim: their_curve_gain --> on their curve and 1.86 <!-- claim: measured_gain --> measured. Saturated gas gives 1.7 <!-- claim: gain_saturated_low --> to 2.1 <!-- claim: gain_saturated_high -->, so their explanation can hold for that run, but not with `30 %`.**

At splits `0.5` and `0.7` all six measured points with a pause of `10 min` or more lie above the model even with saturated gas; what fed the bed there is not established.

The steady rate is the rate of the same bed under uninterrupted feed at the same mean liquid flow; the gain is the mean rate of a cycle over the steady rate; the split is the share of the period with the liquid on.

- **What the agreement rests on.** The paper does not print the steady rate, the transfer and heat loss coefficients, the heat capacity (all by citation), the vapour pressure or the heat of vaporization. The first four are recovered from the authors' own calculated curves (Figs. 7A and 8), in two sets. With set 1 the product of a pause is lower than in Figs. 5 and 6; set 2 gives 49.8 <!-- claim: product_set2 --> min of steady rate against 49.9 <!-- claim: fixed_mean -->.
- **Vapour used and vapour brought.** The dry bed of the authors' curves uses 2.9 <!-- claim: ratio_low --> to 4.6 <!-- claim: ratio_high --> times what gas at `30 %` of saturation brings, over the readings that also give the drawn product per pause.
- **An assumption under the headline.** The runs at split `0.1` had a lower mean liquid flow than the others. The page takes the same steady rate for both flows; the drawn and the measured product per pause support this, but no absolute rate is printed.
- **Two rules on the gain, set with planning values known.** `30 %` stays more than `0.5` below the measurement: met. Saturated gas reaches at least `1.76`: met with both sets, missed narrowly at a vapour pressure `11.5 %` lower.
- **Not a better model of the pause.** With the balance over the whole pause the bed dries later than measured, 10.5 <!-- claim: time_98_low --> to 13.3 <!-- claim: time_98_high --> min for `98 %` of the liquid, and the scores on Fig. 1 get worse. The points of Fig. 1 do not separate the authors' dry bed from saturated gas with a balance.
- **When to end a pause.** On this bed the best pause is close to the time at which the liquid is used up, as the paper says. That needs a vapour supply below the mean rate that the cycle has reached by then; with more vapour, or a long wet time, there may be no best pause.
- **Misprints and open steps in the paper (p. 170 unless stated).**
  - The heat of evaporation is printed with a sign that heats the pellet for a positive heat of vaporization; the drawn curves need cooling.
  - The holdups are in mol, while the liquid balance needs a volume fraction.
  - The reference concentration of the evaporation term is not defined; saturation at the gas temperature reproduces the curves.
  - p. 168 gives `10 min` as the shortest period, while Figs. 1 and 2a show one of `6 min`.
  - Two measured points have a higher value in Figs. 5 and 6 than in Fig. 1.
  - Zone C is stated to use the liquid-to-gas coefficient alone; the drawn curves are close to that coefficient in series with the rate constant of the dry surface.
- **Limits.** One bed, one gas flow, digitised figures; no axial conduction; the feeding of dry patches is not settled by the paper, so two closures are run.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the printed pause, the fit of the constants, the dry bed in closed form, the balanced bed solved by pymrm, a second route, and the functions for reuse), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
