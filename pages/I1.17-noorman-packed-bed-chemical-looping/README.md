# I1.17: After Noorman et al. (2007): each of the two mixings of a chemical-looping bed saves a different part of the heat

A packed bed of copper oxide burns methane without mixing it with air: fuel and air take turns, and the air leaves hot. The page solves the repeated cycle for four ways of mixing the bed between the turns, with two sets of heat data and two reduction rates.

- **Structures:** `S4` (transient bed), `S5` (two sharp fronts), `S10` (gas in quasi-steady state as an algebraic row)
- **Reference:** S. Noorman, M. van Sint Annaland and J. A. M. Kuipers, Ind. Eng. Chem. Res. 46(12), 4212-4220 (2007), doi `10.1021/ie061178i` (journal page = PDF page + 4211). Measurements: the same authors, Chem. Eng. Sci. 65, 92-97 (2010), doi `10.1016/j.ces.2009.02.004`.
- **Data:** Figs. 7a, 8, 10b, 14, 15 and 16 of 2007 (curves calculated by the authors) and Figs. 6 and 8 of 2010 (measured), DIGITISED (tier 4); a stored scan of this page's model; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Chemical-looping combustion burns a fuel with the oxygen of a metal oxide, so that the CO2 leaves without nitrogen; in a packed bed, air and fuel take turns. Noorman et al. (2007) propose to mix such a bed for a short time after each turn, by mild fluidisation, preferably with steam. In a calculation with complete and instant mixing for the copper bed of their example the two mixings together raise the share of the heat of the fuel that leaves as air above `1200 K` by 4 <!-- claim: gain_both_min --> to 9 <!-- claim: gain_both_max --> points, to more than 92 <!-- claim: share_both_min --> %, and each saves a different part: mixing after the air keeps heat out of the CO2 and steam, mixing before the air spreads the oxide left at the outlet end, so that less air leaves too cool.** In the four sets of input data used here one mixing alone brings at most two thirds of the gain. How much steam the mixing takes is not known; raising 10 <!-- claim: steam_kg_min --> to 18 <!-- claim: steam_kg_max --> kg from water, per m² of bed and cycle, would use up the whole gain.

In the four sets, 92 <!-- claim: share_both_min --> to 94 <!-- claim: share_both_max --> % of the heat of the fuel leaves as air above `1200 K` with both mixings and 85 <!-- claim: share_none_min --> to 89 <!-- claim: share_none_max --> % with none; mixing only before the air brings three to six tenths of that gain and mixing only after the air between nothing and half. The paper proposes the two mixings and, for the one before the air, the reuse of the heat (p. 4218). The gain falls to 1 to 4 points when air down to `1100 K` is useful; this is a calculation, the two papers measure no such cycle. With a reduction three times faster, or a feed `50 K` hotter, mixing after the air alone brings up to nine tenths of the gain.

- **Where one mixing is enough.** In 23 <!-- claim: scan_two_thirds --> of 88 <!-- claim: scan_cases --> cases one mixing brings more than two thirds of the gain, in 2 <!-- claim: scan_one_is_enough --> it is as good as both. The second mixing adds 2.8 <!-- claim: pair_margin_min --> to 3.7 <!-- claim: pair_margin_max --> points.
- **Price.** The steam worth the gain is 9.9 <!-- claim: steam_kg_min --> to 17.9 <!-- claim: steam_kg_max --> kg per m² and cycle, more when waste heat raises a part of it. The oxide left unused is 8.6 <!-- claim: oxide_both_min --> to 11.4 <!-- claim: oxide_both_max --> % with both mixings and 1.6 <!-- claim: oxide_none_min --> to 5.7 <!-- claim: oxide_none_max --> % with none.
- **Two sets of heat data.** The printed heat of reaction, and a set fitted to Fig. 8; the rises measured in 2010 do not decide between them.
- **Limits.** Mixing is complete and instant (if each mixing levels half of the differences, 62 <!-- claim: mix_half_min --> to 72 <!-- claim: mix_half_max --> % of the gain stays); no heat loss; copper oxide and methane only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the bed in pymrm, the cycle with its heat budget, the front theory, `heat_budget` for a new case), `studies.py` (the runs behind each result, with every defect as an argument), `test_model.py`, `data/` (digitised figures, stored scan, check values, each with a provenance sidecar).
