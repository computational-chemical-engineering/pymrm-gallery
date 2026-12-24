# I1.11: Electrically heated reformer tube: how much of the exit temperature rise is gas diffusion?

Wismann et al. (2019) reform methane in a thin metal tube that is heated by its own electrical resistance and coated inside with a nickel catalyst. For the same conversion the exit must be hotter at higher flow. The page calculates the part of this rise that is diffusion in the gas, with a two-dimensional laminar tube whose wall gas is at reaction equilibrium, and sets it against the measured rise.

- **Structures:** `S6` (two-dimensional tube), `S10` (equilibrium at the wall as algebraic equations)
- **Reference:** S. T. Wismann et al., Science 364(6442), 756-759 (2019), doi `10.1126/science.aaw8775` (journal page = PDF page + 755). Also read: S. T. Wismann, Electrically heated steam methane reforming, PhD thesis, Technical University of Denmark (2019), pp. 47, 48, 67 to 69, 71, 86, 120 and 137 to 139. The supplement of the paper was not consulted.
- **Data:** Fig. 3A and 3D, DIGITISED from the vector drawing (tier 4): measured points, and lines of the authors' model labelled as such; a few markers of the thesis read by eye as a check; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the electrically heated reformer tube of Wismann et al. (2019), the exit has to be hotter at higher flow for the same methane conversion: at `72 %`, 73 <!-- claim: rise_meas_72 --> °C hotter at 1700 than at 340 Nml/min (read from their Fig. 3D). The authors see the limit set by diffusion in the gas in this rise. Calculated for a coat that keeps the gas at the wall at equilibrium, slow diffusion in the laminar gas gives about 19 <!-- claim: rise_gas_72 --> °C of it, a quarter; if the coat is weak near the exit, as the thin residual layer there suggests, it gives less, 12 <!-- claim: residual_rise --> °C in the case computed here. Much of the rest seems to arise behind the full coat, where the exit temperature is measured. So before you read a hotter exit as gas diffusion, calculate the gas part and ask how much catalyst is left at the thermocouple.**

In their Fig. 3A run (`85 %`) the exit temperature is 71 <!-- claim: pos_39 --> K above the thermocouple at the end of the full coat, and the authors' drawn equilibrium temperature rises 24 <!-- claim: eq_rise_4cm --> K from 39 to 43 cm: about 47 <!-- claim: behind_gap --> of the 101 <!-- claim: gap_meas_85 --> K gap arise behind the full coat. The thesis calls the reaction there kinetically limited (p. 67); the cause is not established.

The gas part is an estimate, not a bound: 21 % <!-- claim: share_72_high_d --> to 34 % <!-- claim: share_72_low_d --> for diffusivities `20 %` higher or lower, taken at the end of the full coat.

- **Range.** At `61` to `76 %` the share is 0.21 <!-- claim: share_smallest --> to 0.28 <!-- claim: s1_largest -->, with a largest value of 0.42 <!-- claim: s2_largest --> when diffusivities are `20 %` lower and all bars close the rise. With the flux also rising `20 %` and 1 cm of bare wall it reaches 0.57 <!-- claim: combo_three_bars -->. Above `80 %` the verdict is open.
- **Behind the coat.** A resistance fitted there (uniform, assumed) lowers the share to 0.16 <!-- claim: residual_share -->. The full coat itself is not tested.
- **The rival.** If the whole gap were gas diffusion, the best diffusivity factor would be 0.375 <!-- claim: rival_83_f -->, with a misfit of 3.0 <!-- claim: rival_83_chi --> times the temperature bars (2.4 <!-- claim: rival_two_chi --> without the middle flow).
- **Film.** A 48/11 film is good to 9.9 % <!-- claim: film_scan_worst --> here up to `76 %`; with 10 cm of bare wall it is 25 % <!-- claim: film_bare10 --> too high.
- **Sources.** The thesis labels the middle flow 920 in Fig. 6.2 (elsewhere 1020); the rival fit uses it. It prints the exit thermocouple at `44.5` cm, draws it near 43.
- **Limits.** Radial grid order 0.93 <!-- claim: order_r --> misses its window: second- and third-order errors nearly cancel at about 9 <!-- claim: lin_cells --> cells.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (gas properties, the march with `pymrm`, the film estimate, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
