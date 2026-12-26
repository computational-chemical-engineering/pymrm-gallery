# I1.24: Kumar et al. (2012): how long a three-way converter holds back the fuel, and why the fitness of a model does not show it

Kumar et al. (2012) describe a three-way catalytic converter with oxygen stored in ceria as one mixed cell with seven differential equations, meant for a fuel controller. The page rebuilds the model from the printed constants and compares the time until a small part of the fuel passes, in the gas measured behind a car, in the calculated curves of the paper and in variants of the model.

- **Structures:** `S4` (transient plug flow), `S5` (heat balances), `S7` (gas and washcoat coupled)
- **Reference:** P. Kumar, I. Makki, J. Kerns, K. Grigoriadis, M. Franchek and V. Balakotaiah, Chem. Eng. Sci. 73, 373-387 (2012), doi `10.1016/j.ces.2011.12.001` (journal page = PDF page + 372).
- **Data:** Figs. 3, 5 to 9 and 13, DIGITISED from the vector paths of the PDF (tier 4): measured gas and the authors' calculated curves; independent check values; one set of constants from an offline search. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A three-way catalytic converter burns the unburned fuel and carbon monoxide of a petrol engine (together: the reductant) partly with oxygen that it stores in ceria, so it can hold the reductant back for some seconds when the mixture turns rich, that is, short of air. **In the measurements of Kumar et al. (2012) at `30 mph`, `2 %` of the reductant (a limit chosen here) passes 21 <!-- claim: t2_gas_6 --> s after the step to rich gas with a fresh catalyst and about 6 <!-- claim: t2_gas_8 --> s after it with an aged one, while the calculated curves of the paper, with a fitness (one minus the mean deviation of the conversion) of 0.88 <!-- claim: fitness_paper_6 --> and 0.89 <!-- claim: fitness_paper_8 -->, pass it within the first second. Ten of the same mixed cells in series with the same constants give 14 <!-- claim: t2_ten_6 --> and 3 <!-- claim: t2_ten_8 --> s, and one cell with a ten times faster reduction of the ceria and no diffusion resistance in the washcoat, the porous layer that holds the catalyst, gives 19 <!-- claim: t2_fast_6 --> and 5 <!-- claim: t2_fast_8 --> s, both at a fitness lower by at most 0.02 <!-- claim: fitness_loss -->. So choose and fit a converter model for a fuel controller on the time to the slip limit, not on the mean deviation of the conversion alone.** This holds for the rich side: after the step to lean gas, `5 %` of the oxygen passes later in all these variants than in the measurements.

- **At idle** (aged catalyst) `2 %` passes after 5.1 <!-- claim: t2_gas_9 --> s in the measurements, 4.9 <!-- claim: t2_ten_9 --> s with ten cells and 6.3 <!-- claim: t2_fast_9 --> s with faster ceria.
- **The limit matters.** At `5 %` the paper's curve of the fresh catalyst needs 14.6 <!-- claim: t5_paper_6 --> and 12.6 <!-- claim: t5_paper_6_second --> s in its two rich steps, the measured gas 21.7 <!-- claim: t5_gas_6 --> and 20.9 <!-- claim: t5_gas_6_second --> s.
- **Short pulses.** In the later rich pulses of the three records the measured gas passes `2 %` after 3.3 <!-- claim: pulse_time_gas_min --> s at the earliest, or not at all, and the paper's curve within the first second of each.
- **Spikes.** In Fig. 8 the measured signal has short spikes, also in lean gas. The first after the step touches `2 %` after 4.3 <!-- claim: touch_8 --> s; the page counts the last crossing, 6.4 <!-- claim: t2_gas_8 --> s.
- **No single cause.** More cells and faster ceria both bring the seconds back, so the measurement does not single out the averaging along the axis.
- **A model chosen on the time in Fig. 6** is off by 26 <!-- claim: transfer_time --> % in the time to `2 %` in the worse of the two other records; the one chosen on the fitness is off by nearly the whole time. Its main rise is further from the measured one in two of the three records, and its lean side is worse.
- **Lean side.** `5 %` of the oxidant passes after 8.2 <!-- claim: t5_ox_gas_6 --> s (fresh) and 9.7 <!-- claim: t5_ox_gas_9 --> s (aged, idle) in the measurements and after 11.1 <!-- claim: t5_ox_min --> to 14.5 <!-- claim: t5_ox_max --> s in the variants, which all keep the printed oxidation rate of the ceria. The channel is further from the measured slip than one cell in 6 <!-- claim: lean_further --> of the ten lean pulses and nearer in 1 <!-- claim: lean_nearer -->.
- **What the paper has already.** The averaged state, axial averaging as a main error, and cells in series with a rule for their number (pp. 380-385).
- **Misprints in the paper.** Tables 4 and 7 print the activation energies in kJ/mol K; the nomenclature (p. 386) gives J/mol, and kJ/mol returns the light-off curves of Fig. 13. Table 2 prints the heat capacities in J/kg K without the exponent of K.
- **Limits.** The gas velocity of the car runs was not found in the paper and is read from its calculated curves (the measured times do not need it). The analyser lag, 0.71 <!-- claim: carbon_lag --> s, is known from the total carbon of Fig. 3 only. Hydrocarbons, CO and hydrogen are lumped. Warm runs only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations of the paper, `Converter` for cells and channel in pymrm, the SciPy route, `slip_time`, and `predict` and `measured_time` for reuse), `test_model.py`, `data/` (the digitised figures, the constants of the offline search and the check values, each with a provenance sidecar).
