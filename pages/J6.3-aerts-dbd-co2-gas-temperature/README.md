# J6.3: Aerts et al. (2015): conversion in a reduced CO2 plasma chemistry depends on the gas temperature

Aerts, Somers and Bogaerts (2015) reduced a plasma chemistry for CO2 splitting to 17 reactions, meant for other people's 2D and 3D models. The page runs these reactions pulse by pulse from the printed constants, asks which inputs must be fixed before a computed conversion means anything, and uses a small pymrm model of heat conduction for the gas temperature between the electrodes and behind them.

- **Structures:** `S1` (the chemistry of a parcel of gas in time), `S4` (transient conduction across the gap)
- **Reference:** R. Aerts, W. Somers and A. Bogaerts, ChemSusChem 8(4), 702-716 (2015), doi `10.1002/cssc.201402818`, read from the authors' version (its PDF pages are cited)
- **Also read:** R. Aerts, T. Martens and A. Bogaerts, J. Phys. Chem. C 116, 23257-23273 (2012), doi `10.1021/jp307525t`, and its correction (2014); P. Koelman et al., Plasma Process. Polym. 14, 1600155 (2017), Table A3; V. Vermeiren and A. Bogaerts, J. Phys. Chem. C 124, 18401 (2020), SI Table S4; GRI-Mech 3.0 (mechanism file); V. Kotov et al., arXiv 2312.08808 (2023), Table 2
- **Data:** Figs. 9, 11 and 12 DIGITISED (tier 4, curves of the paper's model); rate constants of the other papers (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the reduced chemistry of Aerts et al. (2015) for splitting CO2 in a dielectric barrier discharge (DBD: many short sparks between two electrodes, at least one of them insulated), the gas temperature is an input as important as the energy.**
At the same energy per molecule its 17 reactions convert 11.6 <!-- claim: c4_x300_129 --> % of the CO2 at `300 K` and 8.8 <!-- claim: c4_x400_129 --> % at `400 K` at a model energy input (plasma energy per volume of gas) of `129 J/cm3`, and 46 <!-- claim: c4_x300_990 --> and 21 <!-- claim: c4_x400_990 --> % at `990 J/cm3` (`18` and `141 J/cm3` on the axis of the measurements, which the paper multiplies by `7`).
With still more energy the conversion stops, at about 54 <!-- claim: c5_stop_300 --> and 21 <!-- claim: c5_stop_400 --> %, because the O atoms made from O2 either end in O2, through ozone, or burn CO, in a proportion set by the constants of O + O2 + M (k14) and O + CO + M (k16), where M, the third body, is any molecule that takes up the heat of the reaction.
Papers of the same group print different values of k16, and that alone moves the stop at `400 K` from 34 <!-- claim: c6_stop_400_k16_2012 --> to 8 <!-- claim: c6_stop_400_k16_co2 --> %.
The paper advises the set only up to `15 %` conversion, but at the energy where the `400 K` run gets there the `300 K` run already has 1.5 <!-- claim: c4_ratio_15 --> times as much: state the temperature and the source of k16 with every result.

This holds for the constants printed in 2015, at `1 atm`, with the electron constants the same at both temperatures and with the dose of a pulse constant after the first `5 s`. The paper itself says that a higher gas temperature speeds up the back reaction of CO and that three-body constants differ between publications (PDF p. 8).

- **What the papers print about the temperature.** The 2015 paper prints none for its own runs and calls the gas close to room temperature; the 2012 description of the model assumes `400 K`. With the printed constants, `400 K` returns the curves of Figs. 11 and 12 within an rms factor of 1.32 <!-- claim: c2_rms_400 -->, and `300 K` within 3.00 <!-- claim: c2_rms_300 -->. Another pair of constants fits at `300 K` (factor 1.19 <!-- claim: c2_rms_rival -->), so the figures do not fix the temperature.
- **With the four constants of 2012 the temperature hardly matters** at `129 J/cm3`: the ratio of the conversions at the two temperatures is 1.031 <!-- claim: c6_all2012_ratio_129 --> instead of 1.31 <!-- claim: c4_ratio_129 -->.
- **Equal energy per volume is another comparison.** The gas at `300 K` then gets less energy per molecule, and the two conversions are about equal at `129 J/cm3`; the page shows both.
- **A hand rule for the stop** agrees with the full set within 0.37 <!-- claim: c5_rule_gap --> points from `300` to `450 K`; `stop_conversion` takes your own constants.
- **The gap.** With conduction only and walls at `300 K`, `40 W` gives a mean gas temperature of 370.9 <!-- claim: c7_mean_40 --> K and `133 W` 484.5 <!-- claim: c7_mean_133 --> K. Behind the electrode the gas is within `1 K` of the wall after 1.25 <!-- claim: c8_length_500 --> cm (`40 W`, `500 ml/min`); a detector farther away than that cannot tell the temperature between the electrodes. The length grows with the flow and with the width of the gap. This does not say how warm the gas was in the experiment.
- **Misprints and conflicts in the papers.**
  - Table 1, reaction 15 (PDF p. 9): the exponent is printed as -17.13/T. Read as `17.13 kJ/mol` it gives the drawn ozone; as printed, the drawn ozone at `5 s` is 134 <!-- claim: c2_o3_ratio --> times the computed one.
  - Reaction 66 of the 2012 paper (p. 23268) is printed O + CO2 + M; Koelman et al. (2017) print O + CO + M with the same number.
  - At `129 J/cm3` Fig. 12 has `8.6 %` conversion and Fig. 9 `10.9 %`. Not explained.
- **Limits.** Gas temperature, pressure and dose per pulse are not printed and are CHOSEN here. The page's run at `400 K` meets the right end of Fig. 9 and lies below it at low energy. The errors of the gap model fall faster than the planned window for the order of convergence (1 <!-- claim: c7_orders_in_window --> of 8 orders inside): a miss, although the error itself is small. The page does not say which value of k16 is right.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the constants, the pulses, the steady state, the hand rule and the pymrm model of the gap), `test_model.py`, `data/` (points read from the figures, constants of the other papers and the check values, each with a provenance sidecar).
