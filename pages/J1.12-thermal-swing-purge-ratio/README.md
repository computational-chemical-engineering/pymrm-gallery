# J1.12: Purge of a thermal-swing adsorber: what the temperature does in Ruthven's two-bed model

Ruthven's book (1984, section 11.2) prints a two-bed adsorption cycle with a hot, clean, countercurrent purge and draws, from J. Chao's thesis data, how much purge a bed needs. The page solves the printed model, derives what a temperature swing does to the purge, and compares both with the drawn curves.

- **Structures:** `S4` (transient bed), `S7` (cyclic steady state)
- **Reference:** D. M. Ruthven, Principles of Adsorption and Adsorption Processes, Wiley-Interscience (1984), section 11.2, pp. 342-352. J. Chao, Ph.D. thesis, University of New Brunswick (1981), is cited by the book and was not consulted.
- **Data:** Figs. 11.6 to 11.8, DIGITISED (tier 6): calculated curves, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the two-bed model printed in Ruthven's book (1984), heating the purge gas lowers the purge volume that just prevents breakthrough in proportion to the adsorption affinity, $b(T_d)/b(T_a)$, at every bed length and cycle time.** This needs a Langmuir isotherm with the same capacity at both temperatures, one linear rate constant, a clean countercurrent purge, isothermal steps and negligible gas hold-up, and it leaves out the heat that the purge must bring. With the other conditions kept, the mass balance makes the same ratio, times the fraction of the feed that is held back, a floor for the purge under any rate law that drives the bed towards equilibrium. **The three hot-purge curves that the book draws from J. Chao's data go below this floor, by up to 1.3 <!-- claim: c5_factor_a -->, 2.8 <!-- claim: c5_factor_b --> and 1.9 <!-- claim: c5_factor_c --> times (digitised from Fig. 11.8); the first lies within the rounding of its labels.** The book's isothermal curves do not follow the printed equations either, and the cause is not established.

Volumes are each at their own temperature; $T_a$ is the adsorption and $T_d$ the purge temperature. Chao's thesis was not available.

- **What agrees.** The best bed length hardly moves with temperature in the drawn curves either.
- **The savings at the best bed length.** The drawn curves give 4.6 <!-- claim: gain_a -->, 30 <!-- claim: gain_b --> and 5.1 <!-- claim: gain_c --> times the isothermal useful load per unit of purge, where the printed equations give 2.25 <!-- claim: model_gain_a -->, 6 <!-- claim: model_gain_b --> and 2.25 <!-- claim: model_gain_c -->. At its own best length the drawn purge ratio of each curve is already too low for the mass balance: 0.91 <!-- claim: best_over_B_a -->, 0.40 <!-- claim: best_over_B_b --> and 0.77 <!-- claim: best_over_B_c --> times b(Td)/b(Ta). For the first, half a unit in one of its labels is enough to lift it over the floor.
- **What the book has already.** For a countercurrent unit with straight equilibrium lines it prints this ratio, inverted and in mole fractions, as the largest enrichment at infinite reflux (Eq. 12.24, p. 389), and for adiabatic driers it estimates the purge from the slope of an operating line (p. 353). This page carries the ratio over to the cyclic bed with a Langmuir isotherm and adds the leak.
- **What the scaling needs.** Under film control the purge ratio is 0.269 <!-- claim: film_lo --> to 0.939 <!-- claim: film_hi --> times the scaled one at the tested conditions, and with a rate constant ten times larger in the hot step 0.764 <!-- claim: khot_lo --> to 0.838 <!-- claim: khot_hi --> times. The floor holds in all these runs. It needs the same capacity at both temperatures: a lower capacity when hot lowers the floor.
- **Label rounding.** Half a unit in both printed labels together, not in one alone, can lift the curve for `lambda_a = 0.8`, `gamma = 0.8` over the floor, not the two curves for `gamma = 0.5`.
- **The isothermal curves** are not redrawn by the printed equations either; the cause is not established. No breakthrough criterion among six from `phi = 0.001` to `0.2` repairs this: at `xi_a = 60`, `lambda_a = 0.2`, `tau_c = 15` the drawn purge stays 1.9 <!-- claim: crit_lo --> to 2.8 <!-- claim: crit_hi --> times the computed one. The floor test does not use the isothermal curves.
- **Misprints.** The text of p. 351 inverts the velocity ratio in its expression for 1/xi_d (definitions on p. 348); the caption of Fig. 11.8 prints lambda_d where the panel prints lambda_a.
- **Limits.** The breakthrough concentration is CHOSEN, since the book prints none. No heating or cooling time, no heat balance: the numbers are not design numbers. The heat demand can set a larger purge (p. 357).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the periodic space-time problem in pymrm, the second route along the characteristics, the equilibrium limit, the digitised curves), `test_model.py`, `data/` (three digitised figures and the check values, each with a provenance sidecar).
