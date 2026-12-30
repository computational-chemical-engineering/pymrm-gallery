# C2.32: Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component

A lumped kinetic model that turns the protein, lipid and carbohydrate content of an alga into yields of biocrude, dissolved products, gas and solids in hot compressed water. The page shows in which order the rows of its rate table give the yields that the paper calculates, and until when the calculated biocrude still depends on the alga. A steady tube with axial dispersion shows where that statement stops.

- **Structures:** `S1` (batch network), `S3` (steady tube with axial dispersion)
- **References:** P. J. Valdez, V. J. Tocco and P. E. Savage, Bioresour. Technol. 163, 123-127 (2014), doi `10.1016/j.biortech.2014.04.013`. P. J. Valdez and P. E. Savage, Algal Res. 2, 416-425 (2013), doi `10.1016/j.algal.2013.08.002`. D. C. Hietala, J. L. Faeth and P. E. Savage, Bioresour. Technol. 214, 102-111 (2016), doi `10.1016/j.biortech.2016.04.067`. P. M. Guirguis, M. S. Seshasayee, B. Motavaf and P. E. Savage, RSC Sustain. 2, 736-756 (2024), doi `10.1039/d3su00458a` (a review of published models).
- **Data:** Tables 1 to 3 as printed; Figs. 2 and 3 of the 2014 paper and Fig. 7 of the 2013 paper, DIGITISED from the vector drawings; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

You know the protein, lipid and carbohydrate content of an alga and want its biocrude yield from liquefaction in hot water, with the rate constants of Valdez, Tocco and Savage (2014). **At `250` and `300 °C`, read the first six rows of their Table 3 in the order protein, lipid, carbohydrate, each first to dissolved products and then to biocrude; and do not use the model to rank algae at `300 °C` from `20 min` on, or at `350` and `400 °C`.** With the row labels as printed at most 3 % <!-- claim: bound_250_round --> of the solids can be left after `20 min` at `250 °C`, while the paper calculates 18 % <!-- claim: left_250 -->; in the order above the table gives every yield that the paper calculates at these two temperatures to within 2 <!-- claim: k2_miss_250 --> wt%. The measured yields do not settle the order, and for the biocrude itself it matters less: the rms distance to the measured yields at `250 °C` is 3.9 <!-- claim: rms_250_component --> instead of 4.8 <!-- claim: rms_250_printed --> wt%. From `20 min` on at `300 °C`, and in all runs at `350` and `400 °C`, the model gives the three algae of the paper the same biocrude per ash-free mass to within 3 <!-- claim: k8_calc_max --> wt%, while the measured yield of the lipid-rich alga is on average about 7 <!-- claim: k8_measured_1 --> wt% higher than that of each of the two protein-rich ones.

You also need what water and a solvent take out of the alga at room temperature (the start of the calculation); the paper gives no rule for an alga without it.

- **Row order.** This order comes first of `720` on the 96 yields that the paper calculates at `250` and `300 °C`; at `350` and `400 °C` they do not tell the order.
- **Limits.** The measured yields do not settle the order, and three algae do not show that lipid causes the higher yield. Strong mixing brings the composition back. Times include a heat-up; do not use constants below `10 min` (`20 min` at `250 °C`).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (network, batch, ranking, the pymrm `Tube`, the reuse function `batch_yields`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised figures and the check values, each with a provenance sidecar).
