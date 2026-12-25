# B3.14: Pyrolysis of a dry wood chip (Park, Atreya and Baum 2010): the heat taken up by the escaping gas counts for the time, its pressure hardly for oil or time

Park, Atreya and Baum (2010) heated dry wood spheres in a furnace and modelled conduction, reactions, the flow of tar and gas, and the pressure inside. The page solves their equations with and without the pressure equation, and shows how the model without it can check itself.

- **Structures:** `S4` (transient balances in one dimension), `S10` (pressure and flow coupled)
- **Reference:** W. C. Park, A. Atreya and H. R. Baum, Combustion and Flame 157, 481-494 (2010), doi `10.1016/j.combustflame.2009.10.006` (journal page = PDF page + 480). No correction was found (Crossref and the journal, 25 December 2026). Also read: C. Di Blasi, Prog. Energy Combust. Sci. 34, 47-90 (2008), pp. 72-74, not the papers cited there; M. Corbetta et al., Energy Fuels 28, 3884-3898 (2014), Supporting Information, for a second set of permeabilities.
- **Data:** Figs. 2 and 3 and the split times of Fig. 16, measured, DIGITISED (tier 4); the authors' model lines of Figs. 11 to 13 and 15 to 18, DIGITISED; two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**To calculate the oil and the time of a dry wood chip that stays whole, you can leave out the pressure inside; for the time you cannot leave out the heat that the escaping gas takes up.** This holds in the model of Park, Atreya and Baum (2010) for a `25 mm` sphere in a furnace of `688` to `879 K`. If the gas simply leaves, the oil is at most 0.2 <!-- claim: cost_oil_max --> points (hundredths of the mass of the dry wood) higher than in the full model, and the time to 95 % of the final mass loss changes by less than 0.1 <!-- claim: cost_t95_max --> %. Without the heat of the gas, with the printed constants, that time is 5 <!-- claim: gas_heat_shorter_min --> to 15 <!-- claim: gas_heat_shorter_max --> % shorter and the oil at most 0.6 <!-- claim: gas_heat_oil_max --> points higher. With much tighter char the pressure counts more, and the simple model can estimate this itself: at the end of the run it gave at most that estimate plus 0.1 <!-- claim: excess_max --> point more oil than the full model, in every case tried with wood of `630 kg/m3` and cracking at the printed rate or faster. Moist wood and chips that split were not calculated.

- **Known before.** Di Blasi (2008, pp. 72-74) reports that constant pressure hardly changes the predictions at typical permeabilities, and that convective heat transport counts for the time.
- **The estimate** weighs the tar cracking with the pressure calculated afterwards. Tried for `10` to `100 mm`, final yields only; it can be too large.
- **It is the char.** At `879 K`, with char ten times tighter the simple model gives 1.05 <!-- claim: perm_char_879 --> points more oil than the full model; wood a hundred times tighter changes this by less than `0.01`.
- **What Park et al. say.** Their abstract calls the pressure "quite important": it controls how the products leave, and so affects the heat transfer and the time for cracking. The paper shows no run without it. Here the flow does count, through its heat, but with the printed permeabilities it can be calculated without the pressure equation: the oil then changes by at most 0.2 <!-- claim: cost_oil_max --> points up to `879 K` and by 0.51 <!-- claim: hot_oil_1180 --> at `1180 K`, the hottest furnace they calculate. Their use of the pressure to discuss splitting stays.
- **Agreement.** The measured mass is met within 0.033 <!-- claim: measured_Y_max --> (rms) from `688 K` up, not at `638 K` (0.117 <!-- claim: measured_Y_638 -->). Oil, gas and pressure were not measured.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm route `Sphere`, the second route `march`, the estimate `afterwards`, the function to reuse `without_pressure`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (digitised figures and two tables of check values, each with a provenance sidecar).
