# I1.21: Olsson et al. (2015): how much of the ammonia stored on an SCR catalyst removes NO when the catalyst heats up

Olsson et al. (2015) print a three-site kinetic model for the reduction of NO with ammonia (SCR) on a Cu-chabazite monolith. The page rebuilds it with a film and a resolved washcoat, scores it on the digitised figures, and then makes a run that the paper does not print: the ammonia dosing stops while gas with NO flows on, and the catalyst heats up.

- **Structures:** `S4` (transient plug flow), `S7` (gas and store coupled), `S8` (resolved washcoat in every cell)
- **Reference:** L. Olsson, K. Wijayanti, K. Leistner, A. Kumar, S. Y. Joshi, K. Kamasamudram, N. W. Currier and A. Yezerets, Appl. Catal. B 174-175, 212-224 (2015), doi `10.1016/j.apcatb.2015.02.037` (journal page = PDF page + 211). The film coefficient is that of Olsson, Sjovall and Blint (2008), Appl. Catal. B 81, 203-217, p. 206.
- **Data:** Figs. 6, 8b, 10 and 11, DIGITISED (tier 4): measured lines and the authors' drawn lines; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

An SCR catalyst removes nitrogen monoxide (NO) from exhaust gas by a reaction with ammonia, and it stores ammonia while it is cool. This page calculates what becomes of that store when the ammonia dosing has stopped, gas with `400 ppm` NO flows on, and the whole catalyst is heated evenly from `200` to `400 °C` at `1 K/s` and kept there, with the constants that Olsson et al. (2015) determined for one Cu-chabazite catalyst on a monolith (a honeycomb of channels). **Whether 45 <!-- claim: store_low --> or 90 <!-- claim: store_high --> mol of ammonia per m³ of monolith had been stored, nearly the same amount, about 35 <!-- claim: used_full -->, removes NO, and most of the rest leaves as ammonia.** The larger store leaves at a higher concentration, so the catalyst is empty after nearly the same time, and only the NO that arrives in that time can use it; more NO, more gas or a slower ramp raises the amount. The paper has no such run to compare with, and in its run with NO, where the dosing stays on, more ammonia leaves on heating through most of this range than the model gives.

- **Time.** The NO leaving passes half of its feed after 228 <!-- claim: time_low --> s with the small store and 234 <!-- claim: time_high --> s with the large one, while the ammonia peak rises from 379 <!-- claim: peak_low --> to 859 <!-- claim: peak_high --> ppm.
- **The ceiling belongs to the conditions.** It is the amount used after filling at a dose (NH3 per NO in the feed) of 1. On 24 cells it is 35.7 <!-- claim: ceil_400_1 --> for the run above, 21.5 <!-- claim: ceil_200_1 --> at `200 ppm` NO, 57.6 <!-- claim: ceil_800_1 --> at `800 ppm`, 65.6 <!-- claim: ceil_400_025 --> at `0.25 K/s`, 21.9 <!-- claim: ceil_400_5 --> at `5 K/s` and 53.4 <!-- claim: ceil_flow2 --> at twice the flow. In the eight combinations of NO level, ramp and flow that were run, all from `200` to `400 °C`, it rises by at most 10 % <!-- claim: c4_rise_max --> up to a dose of 6. Another start or end temperature can change it too; the 10 % was not computed there. When the inlet gas jumps to `400 °C` the amount is 21 <!-- claim: r6_jump_1 -->.
- **The price of a small store.** A dose that keeps the ammonia peak of the ramp at `10 ppm` (chosen) gives a NO conversion of 0.614 <!-- claim: c7_X --> at `200 °C`; an NH3/NO ratio of one gives 0.917 <!-- claim: X_full -->.
- **What moves the 35.** Changing constants and transport resistances one at a time moves the used amount between 31.8 <!-- claim: r6_min --> and 38.8 <!-- claim: r6_max --> (24 cells, doses 0.8 and 1).
- **No independent test.** With the printed constants the page returns the steady levels of the authors' drawn lines, but many of the constants were tuned to the paper's own runs.
- **Limits.** The paper's runs have one catalyst, one flow and `400 ppm` NO. No NO2, no hydrocarbons, no heat balance. Channel diameter, washcoat density, gas diffusivity and the reference temperature of the flow are not printed and are chosen. A division of the store into a used and a lost part was not found in the two papers read.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`Channel`, `ramp`, `front_theory`, the paper's own runs, and `split_store` and `fast_limit` for reuse), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
