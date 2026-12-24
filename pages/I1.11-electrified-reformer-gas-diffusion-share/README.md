# I1.11: Electrically heated reformer tube: how much of the exit temperature is gas diffusion?

Wismann et al. (2019) reform methane in a thin metal tube that is heated by its own electrical resistance and coated inside with a nickel catalyst. For the same conversion the exit must be hotter at higher flow. The page calculates the part of this rise that is diffusion in the gas, with a two-dimensional laminar tube whose wall gas is at reaction equilibrium, and sets it against the measured rise.

- **Structures:** `S6` (two-dimensional tube), `S10` (equilibrium at the wall as algebraic equations)
- **Reference:** S. T. Wismann et al., Science 364(6442), 756-759 (2019), doi `10.1126/science.aaw8775` (journal page = PDF page + 755). Also read: S. T. Wismann, Electrically heated steam methane reforming, PhD thesis, Technical University of Denmark (2019), pp. 47, 48, 67 to 69. The supplement of the paper was not consulted.
- **Data:** Fig. 3A and 3D, DIGITISED from the vector drawing (tier 4): measured points, and lines of the authors' model labelled as such; a few markers of the thesis read by eye as a check; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the electrically heated reformer tube of Wismann et al. (2019), the exit has to be hotter at higher flow for the same methane conversion: at `72 %`, 73 <!-- claim: rise_meas_72 --> °C hotter at 1700 than at 340 Nml/min. The authors see the limit set by diffusion in the gas in this rise. Calculated without any catalyst kinetics, slow diffusion in the laminar gas gives 19 <!-- claim: rise_gas_72 --> °C of it, about a quarter (21 % <!-- claim: share_72_high_d --> to 34 % <!-- claim: share_72_low_d --> for diffusivities `20 %` higher or lower). So a hotter exit at higher flow is not by itself a measure of gas diffusion. These data do not say where the rest comes from; the first author's thesis places the thermocouple behind the full coat, where it calls the reaction kinetically limited.**

The paper cites its fig. S10 for the external limitation; that figure is in the supplement, which was not consulted.

- **Range.** From `61` to `76 %` conversion the calculated gas part is 0.21 <!-- claim: share_smallest --> to 0.28 <!-- claim: s1_largest --> of the measured rise from 340 to 1700 Nml/min. In the worst corner (diffusivities `20 %` lower, all bars closing the rise) the largest value there is 0.42 <!-- claim: s2_largest -->. At `85 %` it is 0.42 <!-- claim: share_85 -->, with a worst corner of 0.68 <!-- claim: corner_85 -->: above `82 %` the verdict is open.
- **The rival.** If all of the gap were gas diffusion, the best single factor on the diffusivities would be 0.375 <!-- claim: rival_83_f -->, and the misfit would still be 3.0 <!-- claim: rival_83_chi --> times the temperature bars (seven points up to `83 %`).
- **Fig. 3A.** The drawn conversion line of the authors' model behaves as the gas on the axis (0.20 <!-- claim: line_centre --> points rms after refitting the heat flux and the diffusivities), not as the mixed gas (3.92 <!-- claim: line_cup --> points). The fit does not fix the diffusivities.
- **Film estimate.** A film with a Sherwood number of 48/11 is good to 9.9 % <!-- claim: film_scan_worst --> up to `76 %` conversion, and 31 % <!-- claim: film_error_85 --> too high at `85 %`.
- **What the sources print differently.** The middle flow is 1020 Nml/min in the paper and in Fig. 6.1 of the thesis, 920 in its Fig. 6.2; no verdict rests on that series. The thesis prints 44.5 cm for the thermocouple of the exit temperature; its Fig. 6.1 and Fig. 3A of the paper show it near 43 cm.
- **Limits.** The gas properties and the model are the page's choice. The radial grid order on 10, 20 and 40 cells is 0.93 <!-- claim: order_r -->, outside the window set for it; the whole radial ladder moves the gap by less than a thousandth. The cause of the rest of the rise is not established.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (gas properties, the march with `pymrm`, the film estimate, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
