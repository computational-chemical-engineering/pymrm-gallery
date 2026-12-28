# J6.3: Aerts et al. (2015): conversion in a reduced CO2 plasma chemistry depends on the gas temperature

Aerts, Somers and Bogaerts (2015) reduced a plasma chemistry for CO2 splitting to 17 reactions, meant for other people's 2D and 3D models. The page runs these reactions pulse by pulse from the printed constants, asks which inputs must be fixed before a computed conversion means anything, and uses a small pymrm model of heat conduction for the gas temperature between the electrodes and behind them.

- **Structures:** `S1` (the chemistry of a parcel of gas in time), `S4` (transient conduction across the gap)
- **Reference:** R. Aerts, W. Somers and A. Bogaerts, ChemSusChem 8(4), 702-716 (2015), doi `10.1002/cssc.201402818`, read from the authors' version (its PDF pages are cited)
- **Also read:** R. Aerts, T. Martens and A. Bogaerts, J. Phys. Chem. C 116, 23257-23273 (2012), doi `10.1021/jp307525t`, and its correction (2014); P. Koelman et al., Plasma Process. Polym. 14, 1600155 (2017), Table A3; V. Vermeiren and A. Bogaerts, J. Phys. Chem. C 124, 18401 (2020), SI Table S4; GRI-Mech 3.0 (mechanism file); V. Kotov et al., arXiv 2312.08808 (2023), Table 2
- **Data:** Figs. 9, 11 and 12 DIGITISED (tier 4, curves of the paper's model); rate constants of the other papers (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A conversion computed with the 17 reactions of Aerts et al. (2015) for splitting CO2 in a dielectric barrier discharge (a gas gap crossed by many short sparks) depends on the gas temperature, so the temperature must be stated with it.**
With the constants printed there and the same energy per molecule (`129 J` per cm3 of gas at `400 K`), the set converts 11.6 <!-- claim: c4_x300_129 --> % of the CO2 at `300 K` and 8.8 <!-- claim: c4_x400_129 --> % at `400 K`, because in the warmer gas more of the O atoms burn CO back to CO2.
At the same energy per volume, `129 J/cm3`, the gas at `300 K` converts 9.0 <!-- claim: c4_vol_x300_129 --> %, about as much as at `400 K`.
With the constants of O + O2 + M and O + CO + M (M is any third molecule) from the group's 2012 paper the difference at this energy nearly vanishes per molecule (12.5 <!-- claim: c6_k1416_x300_129 --> and 12.2 <!-- claim: c6_k1416_x400_129 --> %), but not per volume (9.6 <!-- claim: c6_k1416_vol_x300_129 --> and 12.2 <!-- claim: c6_k1416_x400_129 --> %).
State with every result the gas temperature, the source of these two constants and the basis of the energy, and use the set only up to `15 %` conversion, as its authors advise.

Conditions: `1 atm`, the same electron constants at both temperatures, `0.75 J/cm3` per pulse (CHOSEN), energies on the scale of the paper's model (`7` times the measured one, counted per cm3). That a warmer gas speeds up the back reaction is in the paper (PDF p. 8).

- **The temperature behind the figures.** The 2015 paper prints none for its runs; the 2012 description assumes `400 K`. With the printed constants, `400 K` returns Figs. 11 and 12 within an rms factor of 1.32 <!-- claim: c2_rms_400 -->, `300 K` within 3.00 <!-- claim: c2_rms_300 -->. With `0.75 atm` and two changed constants, `300 K` fits as well.
- **More energy.** The pulsed runs stop at about 54 <!-- claim: c5_stop_300 --> % at `300 K` and 21 <!-- claim: c5_stop_400 --> % at `400 K`, above the `15 %`; the authors' full model keeps rising there (Fig. 9).
- **The gap.** In a model with conduction only and walls at `300 K`, a detector more than about 2 <!-- claim: c8_length_laminar_133 --> cm behind the electrode (`40` to `133 W`, `500 ml/min`, rod of `13 mm`) cannot tell how warm the gas was between the electrodes.
- **Misprints.** In the authors' version, reaction 15 (PDF p. 9) has the exponent -17.13/T; read as `17.13 kJ/mol` it gives the drawn ozone. Reaction 66 of the 2012 paper (p. 23268) is printed O + CO2 + M; Koelman et al. (2017) print O + CO + M with the same number.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the constants, the pulses, the steady state, the hand rule and the pymrm model of the gap), `test_model.py`, `data/` (points read from the figures, constants of the other papers and the check values, each with a provenance sidecar).
