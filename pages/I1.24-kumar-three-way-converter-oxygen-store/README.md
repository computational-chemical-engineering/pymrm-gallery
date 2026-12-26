# I1.24: Kumar et al. (2012): a three-way converter with an oxygen store, and the time until the first reductant passes

Kumar et al. (2012) describe a three-way catalytic converter with oxygen stored in ceria as one mixed cell with seven differential equations, meant for a fuel controller. The page rebuilds the model from the printed constants and compares the time until a small part of the fuel passes, in the gas measured behind a car, in the calculated curves of the paper and in variants of the model.

- **Structures:** `S4` (transient plug flow), `S5` (heat balances), `S7` (gas and washcoat coupled)
- **Reference:** P. Kumar, I. Makki, J. Kerns, K. Grigoriadis, M. Franchek and V. Balakotaiah, Chem. Eng. Sci. 73, 373-387 (2012), doi `10.1016/j.ces.2011.12.001` (journal page = PDF page + 372).
- **Data:** Figs. 3, 5 to 9 and 13, DIGITISED from the vector paths of the PDF (tier 4): measured gas and the authors' calculated curves; independent check values; one set of constants from an offline search. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A three-way catalytic converter burns the unburned fuel and carbon monoxide of a petrol engine (together: the reductant) partly with oxygen that it stores in ceria, so it can hold the reductant back for some seconds when the mixture turns rich, that is, short of air. **Kumar et al. (2012) measured the gas behind such a converter in three warm runs of one car and calculated it with a model of one mixed cell, in which the main rise of the reductant comes within a few seconds of the measured one. The first `2 %` of the reductant (a limit chosen here) passes 21 <!-- claim: t2_gas_6 -->, 6 <!-- claim: t2_gas_8 --> and 5 <!-- claim: t2_gas_9 --> s after the step to rich gas in the measurements (fresh catalyst and aged catalyst at 30 mph, aged catalyst at idle) and within the first second in the calculated curves. Ten such cells in series, a refinement that the paper proposes (its own rule gives many more cells), give 14 <!-- claim: t2_ten_6 -->, 3 <!-- claim: t2_ten_8 --> and 5 <!-- claim: t2_ten_9 --> s with the same constants and at nearly the same fitness, the paper's measure of overall agreement (one minus the root-mean-square deviation of the conversion). So, for the rich side, a model that has to tell when the first reductant passes should be compared with the measured time to the slip limit in more than one run, as well as by its fitness.**

"Passes `2 %`" means that the gas behind the converter carries `2 %` of the reductant in the feed. At `5 %` the calculated curve of the fresh catalyst needs 14.6 <!-- claim: t5_paper_6 --> s and the measured gas 21.7 <!-- claim: t5_gas_6 --> s.

The gas velocity and, for the aged catalyst, the inlet temperature were not found in the paper and are read from the calculated curves; the measured times do not need them. With `10 %` less or more velocity ten cells pass `2 %` after 16 <!-- claim: u_ten_minus_6 --> and 13 <!-- claim: u_ten_plus_6 --> s (fresh catalyst).

- **The cause is not established.** One cell with a ten times faster reduction of the ceria and no diffusion resistance in the washcoat gives 19 <!-- claim: t2_fast_6 -->, 5 <!-- claim: t2_fast_8 --> and 6 <!-- claim: t2_fast_9 --> s, at a fitness lower by at most 0.02 <!-- claim: fitness_loss -->.
- **One record is not enough.** The variant nearest to the measured time in one record is off by up to 49 <!-- claim: transfer_worst --> % in another.
- **The lean side is different.** After the step to lean gas `5 %` of the oxidant passes after 8.2 <!-- claim: t5_ox_gas_6 --> s (fresh) and 9.7 <!-- claim: t5_ox_gas_9 --> s (aged, idle) in the measurements, and after 11.1 <!-- claim: t5_ox_min --> to 14.5 <!-- claim: t5_ox_max --> s in the variants with the printed oxygen store.
- **What the paper says about it.** The delay "increases as the gas flow rate decreases and the model predicts it accurately" (p. 382). The paper gives it as approximately 25 s (fresh) and 10 s (aged); the measured gas reaches `35 %` of the feed, the main rise, after 25.0 <!-- claim: rise_gas_6 --> and 8.7 <!-- claim: rise_gas_8 --> s. The paper writes that the main error of the model "is due to axial averaging or neglecting of temperature gradient in the solid along the channel length", which it shows for the cold start, and it proposes cells in series to account for axial gradients (p. 385). It proposes the average oxidation state as the set point of a controller (pp. 383-384). The notebook compares that state with the measured time as well.
- **Limits.** Warm runs only; hydrocarbons, CO and hydrogen are lumped.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations of the paper, `Converter` for cells and channel in pymrm, the SciPy route, `slip_time`, and `predict` and `measured_time` for reuse), `test_model.py`, `data/` (the digitised figures, the constants of the offline search and the check values, each with a provenance sidecar).
