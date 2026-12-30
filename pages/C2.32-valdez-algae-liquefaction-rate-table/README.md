# C2.32: Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component

A lumped kinetic model that turns the protein, lipid and carbohydrate content of an alga into yields of biocrude, dissolved products, gas and solids in hot compressed water. The page shows in which order the rows of its rate table give the yields that the paper calculates, how much that order changes the calculated biocrude, and until when the calculated biocrude still depends on the alga. A steady tube with axial dispersion shows where that statement stops.

- **Structures:** `S1` (batch network), `S3` (steady tube with axial dispersion)
- **References:** P. J. Valdez, V. J. Tocco and P. E. Savage, Bioresour. Technol. 163, 123-127 (2014), doi `10.1016/j.biortech.2014.04.013`. P. J. Valdez and P. E. Savage, Algal Res. 2, 416-425 (2013), doi `10.1016/j.algal.2013.08.002`. D. C. Hietala, J. L. Faeth and P. E. Savage, Bioresour. Technol. 214, 102-111 (2016), doi `10.1016/j.biortech.2016.04.067`. P. M. Guirguis, M. S. Seshasayee, B. Motavaf and P. E. Savage, RSC Sustain. 2, 736-756 (2024), doi `10.1039/d3su00458a` (a review of published models). J. D. Sheehan and P. E. Savage, Bioresour. Technol. 239, 144-150 (2017), doi `10.1016/j.biortech.2017.05.013` (a refit of the network with Arrhenius constants; main text read, supplement not).
- **Data:** Tables 1 to 3 as printed, and Table 2 of the 2017 paper; Figs. 2 and 3 of the 2014 paper and Fig. 7 of the 2013 paper, DIGITISED from the vector drawings; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

You know the protein, lipid and carbohydrate content of an alga and want its biocrude yield from liquefaction in hot water, with the rate constants of Valdez, Tocco and Savage (2014). **At `250` and `300 °C`, take the first six numbers in a column of their Table 3, from top to bottom, as protein to dissolved products, protein to biocrude, lipid to dissolved products, lipid to biocrude, carbohydrate to dissolved products, carbohydrate to biocrude; and do not use the model to rank algae at `300 °C` from `20 min` on, or at `350` and `400 °C`.** With the row labels as printed at most 3 % <!-- claim: bound_250_round --> of the solids can be left after `20 min` at `250 °C`, while the paper calculates 18 % <!-- claim: left_250 -->; in the order above the table gives every yield that the paper calculates at these two temperatures to within 2 <!-- claim: k2_miss_250 --> wt%. The measured yields do not settle the order (the rms distance to the measured biocrude at `250 °C` is 3.9 <!-- claim: rms_250_component --> instead of 4.8 <!-- claim: rms_250_printed --> wt%), but it changes the result: for the lipid-rich alga of the paper the calculated biocrude after `20 min` at `250 °C` is 26 <!-- claim: order_cp_250_component --> instead of 19 <!-- claim: order_cp_250_printed --> wt% of the dry alga. From `20 min` on at `300 °C`, and in all runs at `350` and `400 °C`, the model gives the three algae of the paper the same biocrude per ash-free mass to within 3 <!-- claim: k8_calc_max --> wt%, while the measured yield of the lipid-rich alga is on average about 7 <!-- claim: k8_measured_1 --> wt% higher than that of each of the two protein-rich ones.

The calculation starts from what water and dichloromethane take out of your alga at room temperature; the paper gives no rule without it.

- **Row order.** Of `720` possible orders this one comes closest to the 96 yields that the paper calculates at `250` and `300 °C`; at `350` and `400 °C` they do not tell it.
- **Ranking at `250 °C`.** The model puts the lipid-rich alga below the two others, as measured, but does not rank these two.
- **Limits.** The constants come from batch runs with `15 wt%` alga, of `10 min` (`20 min` at `250 °C`) or longer. In a well-mixed tube the calculated biocrude depends on the composition also at `350` and `400 °C`. Three algae do not show that lipid causes the higher yield.
- **Between two temperatures.** The 2014 paper gives no rule; a later paper does, with other constants (`arrhenius_constants`): rms 5.9 <!-- claim: refit_rms_250 --> wt% from the measured biocrude at `250 °C`, 7.8 <!-- claim: refit_rms_400 --> at `400 °C`, and no measured ranking of the algae either.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (network, batch, ranking, the pymrm `Tube`, the reuse function `batch_yields`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised figures and the check values, each with a provenance sidecar).
