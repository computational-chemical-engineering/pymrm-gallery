# I1.17: After Noorman et al. (2007): the two mixings of a chemical-looping bed work as a pair

A packed bed of copper oxide burns methane without mixing it with air: fuel and air take turns, and the air leaves hot. The page solves the repeated cycle for four ways of mixing the bed between the turns, with two sets of heat data and two reduction rates.

- **Structures:** `S4` (transient bed), `S5` (two sharp fronts), `S10` (gas in quasi-steady state as an algebraic row)
- **Reference:** S. Noorman, M. van Sint Annaland and J. A. M. Kuipers, Ind. Eng. Chem. Res. 46(12), 4212-4220 (2007), doi `10.1021/ie061178i` (journal page = PDF page + 4211). Measurements: the same authors, Chem. Eng. Sci. 65, 92-97 (2010), doi `10.1016/j.ces.2009.02.004`.
- **Data:** Figs. 7a, 8, 10b, 14, 15 and 16 of 2007 (curves calculated by the authors) and Figs. 6 and 8 of 2010 (measured), DIGITISED (tier 4); a stored scan of this page's model; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In chemical-looping combustion, which burns a fuel with the oxygen of a metal oxide so that the CO2 leaves without nitrogen, a packed bed can take turns between air and fuel; the two short mixings per cycle that Noorman et al. (2007) propose, bursts of steam that stir the bed, work as a pair. In a calculation for their copper bed with methane, `92 to 95 %` of the heat of the fuel leaves as air above `1200 K` with both mixings and `84 to 89 %` with none; mixing only before the air brings a third to two thirds of that gain, mixing only after the air between nothing and half.** Mixing after the air keeps the hot end of the bed from giving its heat to the CO2 and steam, but the gain reaches the hot air only when the bed is also mixed before the air, which spreads the oxide that the fuel left at the outlet end. The price is more copper oxide that stays unused, and steam: to raise about `10 to 18 kg` from water, per m² of bed and cycle, takes as much heat as the two mixings bring. The gain falls to `1 to 4 points` when air down to `1100 K` is useful; this is a calculation, the two papers measure no such cycle.

The proposal to mix twice, and the reuse of the heat by mixing, are the paper's (pp. 4217-4219). The page adds the size of the gain, its split over the two mixings and the price.

- **Share of the heat of the fuel in air above the stop temperature.** The four sets give 92.5 <!-- claim: share_both_min --> to 94.2 <!-- claim: share_both_max --> % with both mixings and 84.5 <!-- claim: share_none_min --> to 88.9 <!-- claim: share_none_max --> % with none. In every set both mixings beat the better single one by at least 2 points.
- **Where one mixing is enough.** In 23 <!-- claim: scan_two_thirds --> of 88 <!-- claim: scan_cases --> cases of the scan one mixing brings more than two thirds of the gain, and in 2 <!-- claim: scan_one_is_enough --> it is as good as both.
- **Price.** The steam worth the gain is 9.9 <!-- claim: steam_kg_min --> to 17.9 <!-- claim: steam_kg_max --> kg per m² and cycle, an upper value because waste heat can raise it. The oxide left unused is 8.6 <!-- claim: oxide_both_min --> to 11.4 <!-- claim: oxide_both_max --> % with both mixings and 1.6 <!-- claim: oxide_none_min --> to 5.7 <!-- claim: oxide_none_max --> % with none.
- **Two sets of heat data.** The page carries the printed heat of reaction with tabulated heat capacities and a set fitted to Fig. 8; the section on parameters says why. The rises measured in 2010 do not decide between them.
- **Limits.** Mixing is complete and instant, the bed loses no heat, gas and particles have one temperature. The hottest point of a bed is known to 10 K only. Copper oxide and methane only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the bed in pymrm, the cycle with its heat budget, the front theory, `heat_budget` for a new case), `studies.py` (the runs behind each result, with every defect as an argument), `test_model.py`, `data/` (digitised figures, stored scan, check values, each with a provenance sidecar).
