# B1.13: Gheorghiu and Coppens (2004): optimal pore networks in a catalyst pellet, and what an equal effectiveness factor means

A square nanoporous pellet with a first-order reaction is crossed by straight large pores. Gheorghiu and Coppens (2004) optimise the width and position of all pores for the highest yield and compare the result with uniform and self-similar networks. The page rebuilds the model with resolved pores, redraws the digitised figures, finds the best networks with an adjoint gradient, and computes the best yield at every catalyst content.

- **Structures:** `S6` (elliptic problem in two dimensions, resolved geometry)
- **Reference:** S. Gheorghiu and M.-O. Coppens, AIChE J. 50(4), 812-820 (2004), doi `10.1002/aic.10076` (journal page = PDF page + 811). Later work read for comparison: E. Johannessen, G. Wang and M.-O. Coppens, Ind. Eng. Chem. Res. 46, 4245-4256 (2007), doi `10.1021/ie061444s`; its effectiveness factor divides by the volume of the whole pellet, so it is not the one of the 2004 paper.
- **Data:** Figs. 1, 4, 5 and 6 and the insets, DIGITISED (tier 6): computed curves and drawings of the paper, not measurements; two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Equal effectiveness factors do not show that two pore networks are equally good, because near the best yield the amount of catalyst hardly matters.** Gheorghiu and Coppens (2004) found that their best self-similar pore network (a wide central pore with smaller copies of the whole pattern on both sides) has virtually the effectiveness factor (the rate per amount of catalyst, relative to a pellet without diffusion limitation) of the best network of all, which still yields about "15%" more from the same pellet (molecular diffusion in the pores, `15 x 15` pores, Thiele modulus `100`). Rebuilt here with half the pellet side as length, a network re-optimised for `20 %` less catalyst loses about `1 %` of the best yield (a fraction of 0.0093 <!-- claim: n1_loss_at_080 -->), while its effectiveness factor rises. The equality depends on the case: from `7` to `31` pores per side the ratio of the two effectiveness factors falls from 1.05 <!-- claim: n2_eta_7 --> to 0.90 <!-- claim: n2_eta_31 -->, while the best network yields 1.09 <!-- claim: n2_yield_min --> to 1.13 <!-- claim: n2_yield_max --> times as much throughout. To judge the shape of a network, compare at equal catalyst content, where yield and effectiveness factor rank networks alike; to choose a pellet of given volume, compare yields.

- **Credit.** The paper itself calls the optima shallow (p. 815), calls yield and effectiveness factor equivalent at equal porosity (p. 816), and prints both the equal effectiveness factor and the yield gap (p. 817). Johannessen et al. (2007) call their (per pellet volume) effectiveness factor often insensitive to the decision variables (p. 4247). The page adds how much catalyst the shallowness is worth.
- **Other laws.** At the ratios of the paper and a modulus of `100` the best network yields 1.1275 <!-- claim: gap_mol --> (molecular), 1.0707 <!-- claim: gap_mix --> (both resistances) and 1.0142 <!-- claim: gap_kn --> (Knudsen) times the best self-similar one. At a modulus of `10` the order is the opposite.
- **Scope: a fixed number of pores.** With molecular diffusion a uniform grid of `31 x 31` pores yields 1.07 <!-- claim: n4_mol --> times as much as the best `15 x 15` network.
- **Not printed in the paper, scored as readings.** Figs. 4 and 5 follow with half the side as length in Eqs. 3 and 4, Fig. 6 with half the side in Eq. 4 only. The similarity ratio, the diffusivity where pores cross and the pore number of Fig. 5 are chosen the same way. On the full side the yield gap is 1.0709 <!-- claim: full_gap --> and `1 %` of yield is worth the catalyst down to 0.844 <!-- claim: full_content --> of the best content.
- **Misprint.** The first Notation entry for the modulus (p. 819) lacks the square root of Eq. 3; the last entry in the same column has it.
- **Limits.** The self-similar point of Fig. 5 at a modulus of `316` is missed: the digitised effectiveness factor is 0.623 <!-- claim: c5_eta_read_over_model --> times the computed one; the cause is not established. "Best" means the best of the starts that were run; with Knudsen diffusion many scattered starts end in poorer networks.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pellet, its adjoint gradient, the optimiser and the comparisons), `test_model.py`, `data/` (digitised figures and two tables of check values, each with a provenance sidecar).
