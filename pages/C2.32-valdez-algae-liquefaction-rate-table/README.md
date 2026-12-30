# C2.32: Hydrothermal liquefaction of microalgae (Valdez, Tocco and Savage 2014): read the rate table by component

A lumped kinetic model that turns the protein, lipid and carbohydrate content of an alga into yields of biocrude, dissolved products, gas and solids in hot compressed water. The page shows in which order the rows of its rate table give the yields that the paper draws, and until when the biocrude still depends on the alga. A steady tube with axial dispersion shows where that statement stops.

- **Structures:** `S1` (batch network), `S3` (steady tube with axial dispersion)
- **References:** P. J. Valdez, V. J. Tocco and P. E. Savage, Bioresour. Technol. 163, 123-127 (2014), doi `10.1016/j.biortech.2014.04.013`. P. J. Valdez and P. E. Savage, Algal Res. 2, 416-425 (2013), doi `10.1016/j.algal.2013.08.002`. D. C. Hietala, J. L. Faeth and P. E. Savage, Bioresour. Technol. 214, 102-111 (2016), doi `10.1016/j.biortech.2016.04.067`. P. M. Guirguis, M. S. Seshasayee, B. Motavaf and P. E. Savage, RSC Sustain. 2, 736-756 (2024), doi `10.1039/d3su00458a` (a review of published models).
- **Data:** Tables 1 to 3 as printed; Figs. 2 and 3 of the 2014 paper and Fig. 7 of the 2013 paper, DIGITISED from the vector drawings; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

You know the protein, lipid and carbohydrate content of an alga and want its biocrude yield from liquefaction in hot water, with the rate constants of Valdez, Tocco and Savage (2014). **Read the first six rows of their Table 3 in the order protein, lipid, carbohydrate, each first to dissolved products and then to biocrude, and do not use the model to rank algae at `350` or `400 °C`.** In this order the table gives every yield that the paper draws at `250` and `300 °C` to within 2 <!-- claim: k2_miss_250 --> wt%; with the row labels as printed at most 2.7 % <!-- claim: bound_250 --> of the solids can be left after `20 min` at `250 °C`, and the paper's figure shows 18 % <!-- claim: left_250 -->. At `350` and `400 °C`, after `12 min` or more in a batch, pure protein, pure lipid and pure carbohydrate give the same calculated biocrude to within 2.2 <!-- claim: spread_12 --> wt%, in either order, while in the paper's own runs the lipid-rich alga gave about 7 <!-- claim: k8_measured_1 --> wt% more per ash-free mass than each of the two protein-rich ones. The order matters less for the biocrude itself: the rms distance to the measured yields is 3.9 <!-- claim: rms_250_component --> instead of 4.8 <!-- claim: rms_250_printed --> wt% at `250 °C` and 4.0 <!-- claim: rms_300_component --> instead of 4.2 <!-- claim: rms_300_printed --> wt% at `300 °C`.

- **Which numbers are read from figures.** The calculated yields of the paper and all yields of *Nannochloropsis*.
- **Row order.** Of the `720` orders this one comes first on the 96 yields drawn at `250` and `300 °C`. The printed labels miss the dissolved products by up to 19.1 <!-- claim: miss_printed_250 --> wt%. The late decay of the drawn solids, 0.0309 <!-- claim: slow_rate --> 1/min, carries 0.326 <!-- claim: slow_share --> of the solids in the mean of the three algae; only carbohydrate has nearly the same share in all three.
- **Limits.** At `350` and `400 °C` the drawn yields do not tell the order, and they follow Eq. 5 only with the carbohydrate constant on the dissolved products. The measured yields do not settle the order either: on the eight runs of Table 2 at `250 °C`, over all products, the printed labels are a little closer (sum of squares 1319 <!-- claim: squares_printed --> against 1471 <!-- claim: squares_component -->). Three algae do not show that lipid causes the higher yield.
- **Continuous units.** The composition matters again when the flow is strongly mixed.
- **Times** include a heat-up. Do not use the constants below `10 min`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (network, batch, ranking, the pymrm `Tube`, the reuse function `batch_yields`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised figures and the check values, each with a provenance sidecar).
