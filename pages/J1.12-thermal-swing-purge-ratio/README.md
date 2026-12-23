# J1.12: Purge of a thermal-swing adsorber: what the temperature does in Ruthven's two-bed model

Ruthven's book (1984, section 11.2) prints a two-bed adsorption cycle with a hot, clean, countercurrent purge and draws, from J. Chao's thesis data, how much purge a bed needs. The page solves the printed model, derives what a temperature swing does to the purge, and compares both with the drawn curves.

- **Structures:** `S4` (transient bed), `S7` (cyclic steady state)
- **Reference:** D. M. Ruthven, Principles of Adsorption and Adsorption Processes, Wiley-Interscience (1984), section 11.2, pp. 342-352. J. Chao, Ph.D. thesis, University of New Brunswick (1981), is cited by the book and was not consulted.
- **Data:** Figs. 11.6 to 11.8, DIGITISED (tier 6): calculated curves, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In Ruthven's printed two-bed model, heating the purge saves purge gas in proportion to the loss of affinity: with a Langmuir isotherm of one saturation capacity, a linear driving force with one rate constant, a clean countercurrent purge, isothermal steps and negligible gas hold-up, the purge ratio vd/va that just prevents breakthrough is b(Td)/b(Ta) times its value without a swing, at every bed length and cycle time, and the best bed length does not move.** The same ratio, times the fraction of the feed that is held back, is a floor for any rate law that drives the loading towards equilibrium: a smaller purge volume cannot carry away what the feed brings. **The thermal-swing curves that the book draws from Chao's data go below this floor in long beds, by factors of 1.3 <!-- claim: c5_factor_a -->, 2.8 <!-- claim: c5_factor_b --> and 1.9 <!-- claim: c5_factor_c --> (Fig. 11.8, digitised), and at the best bed length they give 4.6 <!-- claim: gain_a -->, 30 <!-- claim: gain_b --> and 5.1 <!-- claim: gain_c --> times the isothermal useful load per unit of purge, where the printed equations give 2.25 <!-- claim: model_gain_a -->, 6 <!-- claim: model_gain_b --> and 2.25 <!-- claim: model_gain_c -->.** The cause is not established; Chao's thesis was not available.

- **What agrees.** The best bed length hardly moves with temperature in the drawn curves either.
- **What the scaling needs.** Under film control the purge ratio is 0.269 <!-- claim: film_lo --> to 0.939 <!-- claim: film_hi --> times the scaled one at the tested conditions, and with a rate constant ten times larger in the hot step 0.764 <!-- claim: khot_lo --> to 0.838 <!-- claim: khot_hi --> times. The floor holds in all these runs.
- **Label rounding.** Half a unit in the printed labels can lift the curve for `lambda_a = 0.8`, `gamma = 0.8` over the floor, not the two curves for `gamma = 0.5`.
- **The isothermal curves** are not redrawn by the printed equations either; the cause is not established. The floor test does not use them.
- **Misprints.** The text of p. 351 inverts the velocity ratio in its expression for 1/xi_d (definitions on p. 348); the caption of Fig. 11.8 prints lambda_d where the panel prints lambda_a.
- **Limits.** The breakthrough concentration is CHOSEN, since the book prints none. No heating or cooling time, no heat balance: the numbers are not design numbers.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the periodic space-time problem in pymrm, the second route along the characteristics, the equilibrium limit, the digitised curves), `test_model.py`, `data/` (three digitised figures and the check values, each with a provenance sidecar).
