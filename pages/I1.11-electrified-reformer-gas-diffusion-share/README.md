# I1.11: Electrically heated reformer tube: how much of the exit temperature rise is gas diffusion?

Wismann et al. (2019) reform methane in a thin metal tube that is heated by its own electrical resistance and coated inside with a nickel catalyst. For the same conversion the exit must be hotter at higher flow. The page calculates the part of this rise that is diffusion in the gas, with a two-dimensional laminar tube whose wall gas is at reaction equilibrium, and sets it against the measured rise.

- **Structures:** `S6` (two-dimensional tube), `S10` (equilibrium at the wall as algebraic equations)
- **Reference:** S. T. Wismann et al., Science 364(6442), 756-759 (2019), doi `10.1126/science.aaw8775` (journal page = PDF page + 755). Also read: S. T. Wismann, Electrically heated steam methane reforming, PhD thesis, Technical University of Denmark (2019), pp. 47, 48, 67 to 69, 71, 86, 120 and 137 to 139. The supplement of the paper was not consulted.
- **Data:** Fig. 3A and 3D, DIGITISED from the vector drawing (tier 4): measured points, and lines of the authors' model labelled as such; a few markers of the thesis read by eye as a check; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the electrically heated reformer tube of Wismann et al. (2019), the exit has to be hotter at higher flow for the same methane conversion: at `72 %`, 73 <!-- claim: rise_meas_72 --> °C hotter at 1700 than at 340 Nml/min (read from their Fig. 3D). The authors see the limit set by diffusion in the gas in this rise. For a coat that keeps the gas at the wall at equilibrium, diffusion in the laminar gas gives an estimated 19 <!-- claim: rise_gas_72 --> °C of it, a quarter, or a fifth to a half with the other choices tried; if the coat is weak near the exit, like the thin residual layer there, it gives less, 12 <!-- claim: residual_rise --> °C in the case computed here. Near the end of the full coat gas diffusion seems to be the larger part of the distance to equilibrium (calculated for one run, at 1700 Nml/min), but much of the rise seems to come from behind the coat, where the exit temperature is measured. So before you read a hotter exit as gas diffusion, calculate the gas part and ask how much catalyst is left at the thermocouple.**

In their Fig. 3A run (1700 Nml/min, `85 %`) the exit is 71 <!-- claim: pos_39 --> K hotter than the end of the full coat, while the drawn equilibrium temperature (their model, read here as gas on the axis) rises 24 <!-- claim: eq_rise_4cm --> K: about half of the 101 <!-- claim: gap_meas_85 --> K gap arises behind the full coat. The thesis (Fig. 6.1, read by eye) shows a jump there of about `50` K at 1020 Nml/min and `76 %`, and `7` K at 340 and `58 %`. It calls the reaction there kinetically limited (p. 67); the cause is not established. Inside the coat, at `36` cm, the model gives the gas part as about 25 <!-- claim: coat_gas --> of 41 <!-- claim: coat_gap --> K in this run, with the conversion from a heat balance.

- **Range.** The share is 21 % <!-- claim: share_72_high_d --> to 34 % <!-- claim: share_72_low_d --> for diffusivities `20 %` higher or lower. With these `20 %` lower, a flux rising `20 %` and 1 cm of bare wall it is 0.49 <!-- claim: combo_three -->, or 0.57 <!-- claim: combo_three_bars --> if all error bars are taken so that they make the measured rise smaller. With the weak exit it is 0.16 <!-- claim: residual_share -->; at `85 %` conversion 0.42 <!-- claim: share_85 -->.
- **All gas diffusion?** The best single factor on all diffusivities, 0.375 <!-- claim: rival_83_f -->, misses by 3.0 <!-- claim: rival_83_chi --> times the temperature bars.
- **Film estimate.** With Sherwood number 48/11 it is within 9.9 % <!-- claim: film_scan_worst --> of the model from `61` to `76 %` conversion; with 10 cm of bare wall it is 25 % <!-- claim: film_bare10 --> too high.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (gas properties, the march with `pymrm`, the film estimate, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
