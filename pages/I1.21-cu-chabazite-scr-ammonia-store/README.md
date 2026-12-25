# I1.21: Olsson et al. (2015): how much of the ammonia stored on an SCR catalyst removes NO when the catalyst heats up

Olsson et al. (2015) print a three-site kinetic model for the reduction of NO with ammonia (SCR) on a Cu-chabazite monolith. The page rebuilds it with a film and a resolved washcoat, scores it on the digitised figures, and then makes a run that the paper does not print: the ammonia dosing stops and the catalyst heats up.

- **Structures:** `S4` (transient plug flow), `S7` (gas and store coupled), `S8` (resolved washcoat in every cell)
- **Reference:** L. Olsson, K. Wijayanti, K. Leistner, A. Kumar, S. Y. Joshi, K. Kamasamudram, N. W. Currier and A. Yezerets, Appl. Catal. B 174-175, 212-224 (2015), doi `10.1016/j.apcatb.2015.02.037` (journal page = PDF page + 211). The film coefficient is that of Olsson, Sjovall and Blint (2008), Appl. Catal. B 81, 203-217, p. 206.
- **Data:** Figs. 6, 8b, 10 and 11, DIGITISED (tier 4): measured lines and the authors' drawn lines; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**An SCR catalyst removes NO from exhaust gas with ammonia; it stores ammonia while it is cool and gives it off when it heats up. In a model with the constants that Olsson et al. (2015) fitted to one Cu-chabazite monolith, with the ammonia dosing stopped and the whole catalyst heated evenly from `200` to `400 °C` at `1 K/s` in gas with `400 ppm` NO, the useful part of the store has a ceiling: about 35 <!-- claim: used_full --> mol per m³ of catalyst goes to NO, whether the catalyst held 45 <!-- claim: store_low --> or 90 <!-- claim: store_high --> at the start. The reason is time: the more is stored, the higher the concentration at which it leaves, so the catalyst is empty after about four minutes in both cases, and only the NO that arrives in those minutes can use it. More NO or a slower ramp raises the ceiling; what is stored above it leaves mostly as ammonia. This is a calculation: the paper prints no run with the dosing stopped, and at two of its heating steps more ammonia left the catalyst than the model gives.**

- **Time.** NO breaks through after 228 <!-- claim: time_low --> s with the small store and after 234 <!-- claim: time_high --> s with the large one, while the ammonia peak rises from 379 <!-- claim: peak_low --> to 859 <!-- claim: peak_high --> ppm. For fast rates a front formula without fitted numbers gives a flat 27.2 <!-- claim: front_used --> mol/m³ above a critical store of 46 <!-- claim: front_critical -->; the finite rates of the paper add the step to about `35`.
- **Each condition has its own ceiling** (24 cells): 21.5 <!-- claim: ceil_200_1 --> at `200 ppm` NO and 57.6 <!-- claim: ceil_800_1 --> at `800 ppm`, both at `1 K/s`; 65.6 <!-- claim: ceil_400_025 --> at `0.25 K/s` and 21.9 <!-- claim: ceil_400_5 --> at `5 K/s`, both at `400 ppm`. A store of two thirds of the ceiling is nearly all used.
- **The price of a small store.** A dose that keeps the ammonia peak of the ramp at `10 ppm` (chosen) gives a NO conversion of 0.614 <!-- claim: c7_X --> at `200 °C`; an NH3/NO ratio of one gives 0.917 <!-- claim: X_full -->.
- **What moves the 35.** Changes of the constants and of the transport move it between 31.8 <!-- claim: r6_min --> and 38.8 <!-- claim: r6_max -->. With eleven constants refitted to the measured lines of Fig. 11, which release nearly as much ammonia as was measured, it is 37.6 <!-- claim: rival_used --> and as flat; that set is worse on Fig. 8b (27 <!-- claim: refit_fig8b --> against 11 <!-- claim: page_fig8b --> ppm rms) and is no better model.
- **The paper's own lines.** The printed equations return the drawn lines of Figs. 8b, 10 and 11 without an adjusted constant. The drawn lines themselves were fitted to these runs.
- **Slips of the print, none of which changes a result.** Eq. 1 (p. 214) has no minus sign before the convective term. The measured line of Figs. 10a and 11a (pp. 221, 222) is labelled "NH3 Exp." where caption and curve say NO.
- **Limits.** One catalyst, one flow, no NO2, no hydrocarbons, no heat balance. Channel diameter, washcoat density, gas diffusivity and the state of the gas flow are not printed and are chosen. A division of the store into a used and a lost part was not found in the two papers read.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`Channel`, `ramp`, `front_theory`, the paper's own runs, and `split_store` and `fast_limit` for reuse), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
