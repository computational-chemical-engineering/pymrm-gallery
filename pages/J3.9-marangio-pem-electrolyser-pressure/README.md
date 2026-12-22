# J3.9: Marangio, Santarelli and Cali (2009): the pressure penalty of a PEM water electrolyser

Marangio, Santarelli and Cali tested a 12-cell PEM electrolyser stack with up to `7 MPa` at the cathode and fitted a zero-dimensional voltage expression to each test. The page compares the reported voltage penalty of pressure with the Nernst term, splits it into the losses of the paper's own fitted curves, refits the measured points with and without a cathode loss, and resolves the water balance over the membrane.

- **Structures:** `S3`, `S10`
- **Reference:** F. Marangio, M. Santarelli and M. Cali, Int. J. Hydrogen Energy 34, 1143-1158 (2009), doi `10.1016/j.ijhydene.2008.11.083`. One table row of Carmo et al., Int. J. Hydrogen Energy 38, 4901-4934 (2013), doi `10.1016/j.ijhydene.2013.01.151`. The local membrane balance and its closed forms are the page's own.
- **Data:** Figs. 12, 13 and 19 to 23, DIGITISED (tier 4) from the line art; only Fig. 19 shows measured points, for two of the 21 tests. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Most of the voltage that pressure costs on this stack is not thermodynamic. From 1 to 7 MPa at `1 A/cm2` the paper reports `130 mV` (`40 °C`) and `100 mV` (`55 °C`); the Nernst term is 26.254 <!-- claim: nernst_40_mV --> and 27.512 <!-- claim: nernst_55_mV --> mV. The measured points do not settle which loss carries the rest: on the one high-pressure test shown with points, above `0.03 A/cm2`, a fit without any cathode loss, with a free constant voltage or anode constant instead, misses by 13.457 <!-- claim: rms_noc_B_mV --> mV, still a poor fit, and the paper's form by 20.292 <!-- claim: rms_cat_B_mV --> mV with the same number of constants. The point near zero current reverses that order (ratio of the misfits 1.173 <!-- claim: c8_ratio_all_B -->). In the resolved water balance the membrane stays uniformly wet as long as water leaves at the cathode.**

- **The paper's own fitted curves** put 114.61 <!-- claim: split_10_40_ohmic_mV --> mV of the step in the ohmic loss at `40 °C` and 106.31 <!-- claim: split_10_55_cathode_mV --> mV in the cathode loss at `55 °C`. Counted from 2 MPa the ohmic loss leads at both temperatures, so the leader at `55 °C` rests on one test. The drawn step equals the Nernst term at 0.1566 <!-- claim: i_equal_40 --> A/cm2 (`40 °C`) and at 0.2119 <!-- claim: i_equal_55 --> A/cm2 (`55 °C`); at lower currents it is smaller.
- **Test A (`55 °C`, `1 MPa`) says little.** The ratio of its misfits depends on the zero-current voltage, which three figures of the paper draw differently.
- **The fitted diffusivity is not that of a hydrated membrane by the paper's second conductivity law:** it corresponds to a water content of 6.9252 <!-- claim: c12_lambda_min --> to 9.0056 <!-- claim: c12_lambda_max_value -->, where the paper assumes `14` to `25`. The page does not say what the extra resistance is.
- **The pressure term dropped from Eq. 60** was compared near 1 MPa (0.94652 <!-- claim: fig12_dP_MPa --> MPa by the page's reading of Fig. 12). With the printed permeability it grows by 169.87 <!-- claim: c13_growth_40_mV --> mV up to 7 MPa at `40 °C`, more than the reported penalty.
- **The printed permeability sends water to the anode over the whole of test B:** drag and back flow of a wet membrane cancel at 2.9879 <!-- claim: i_c --> A/cm2. In a membrane that gets no water back at the cathode it is 2.8973 <!-- claim: perm_ratio_min --> to 40.788 <!-- claim: perm_ratio_max --> times what the measured voltage allows. The page does not estimate a permeability.
- **Misprints in the equations used:** Eq. 2 (sign, for electrolysis), Eq. 22 (sign against the text), Eq. 24 (pressure gradient missing), Eq. 60 (`K_texte` for the electric permeability), Eq. 64 (the anode loss twice), `K2` and `K4` below Eq. 65 (F missing), Fig. 22 (labels of the `40 °C` curves for 6 and 7 MPa swapped). Eqs. 7 and 8 with Table 1 contain no formation terms.
- **Limits.** Digitised data; the membrane thickness, the anode pressure, the water content of the wet membrane, the local transport laws and the cuts of the refits are CHOSEN. Crossover, heat, transients and liquid held in the cathode chamber are left out.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, the resolved membrane solved with pymrm, the curve fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
