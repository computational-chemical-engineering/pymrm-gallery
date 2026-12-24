# I1.30: the steam rinse of a sorption-enhanced shift column: in the model, steam uptake raises the CO2 peak more than displacement does

Boon, Cobden, van Dijk and van Sint Annaland (2015) simulate a pressure-swing cycle for the sorption-enhanced water-gas shift. In the steam rinse a CO2 peak runs ahead of the steam. The page separates its two causes, the uptake of steam and the lower CO2 loading in the presence of steam, with a closed form and with a pymrm column.

- **Structures:** `S4` (transient column), `S5` (sharp fronts), `S7` (gas and sorbent coupled)
- **Reference:** J. Boon, P. D. Cobden, H. A. J. van Dijk and M. van Sint Annaland, Chem. Eng. Sci. 122, 219-231 (2015), doi `10.1016/j.ces.2014.09.034`. The isotherm, its intervals and Eqs. 7 and 8 are from Boon et al., Chem. Eng. J. 248, 406-414 (2014), doi `10.1016/j.cej.2014.03.056`. Ruthven (1984), `Eq. 7.11`, was read for the size of the axial dispersion.
- **Data:** Figs. 2, 5a-f and 9 of the 2015 paper, from the vector paths of the PDF (tier 6): curves of the authors' model, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Before a pressure-swing column gives up its captured CO2, a steam rinse displaces part of the syngas and a CO2 peak runs ahead of the steam. Boon et al. (2015) put this peak down to the roll-up effect: steam, the stronger adsorbate, displaces CO2. In their model (Case 1, `24 bar`, `400 °C`) the uptake of steam raises the peak more than displacement does, because gas that loses steam is left richer in CO2. Without that uptake a column model keeps 41 % <!-- claim: height_displacement_70 --> of the height; without the displacement it keeps 74 % <!-- claim: height_uptake_70 --> (axial dispersion fitted to their curves; the two shares overlap). The order does not hold for the amount of CO2 in the peak, and it can reverse when several isotherm constants lie at the ends of their `90 %` intervals together; all of this is a model result, not a measurement.**

- **At equilibrium,** without dispersion, the CO2 fraction would rise from 0.251 <!-- claim: drawn_y_plateau --> (read from Fig. 5d) to 0.353 <!-- claim: front_full --> (computed). Uptake alone gives 81 % <!-- claim: share_uptake --> of that rise, displacement alone 20 % <!-- claim: share_displacement --> (69 % <!-- claim: uptake_interval_min --> to 99.3 % <!-- claim: uptake_interval_max --> and 3 % <!-- claim: displacement_interval_min --> to 32 % <!-- claim: displacement_interval_max --> over the `90 %` intervals). Case 1 stays below: Fig. 5d peaks at 0.287 <!-- claim: drawn_peak -->.
- **In the column** uptake alone gives the higher peak at `2.3e-4`, `7e-4` and `8.7e-4 m2/s`. At `7e-4 m2/s`, 16 <!-- claim: corners_reversed --> of the `512` corners of the intervals reverse the order (table computed offline), the worst with 59 % <!-- claim: corner_height_uptake --> against 69 % <!-- claim: corner_height_displacement -->. A corner puts all nine constants at an end: unlikely for independent normal errors.
- **Against the paper.** The 2014 isotherm, its constants moved within printed rounding, redraws Fig. 2 of 2015. From the drawn start the column's peak is 0.2827 <!-- claim: c4_peak -->. The paper's run without steam adsorption, made to assess the rinse, switches both causes off.
- **Limits.** The dispersion is not printed; `7e-4 m2/s` is a compromise between Fig. 5d-f at `194 s` (which alone gives `8e-4`) and `233 s` (where `8e-4` misses the chosen steam-loading limit, 0.0112 <!-- claim: c4_qw_80 --> against `0.010` mol/kg). With half the particle diffusivity `6e-4 m2/s` fits better, but Fig. 9 gives the larger diffusivity. Brought to local equilibrium, the displacement-only column misses the closed form by 0.00025 <!-- claim: c6_displacement --> (window `2e-4`). Isothermal, isobaric, no shift reaction, no cycle. In the rinses measured in 2014 (Fig. 8, p. 413) much more dry gas left than in the authors' model, cause not established.
- **Misprints of 2015, not used here:** the sign of the heat source in Table 1 C (p. 222); mass flow rate in mol/s in the nomenclature (p. 230), kg/s in Table 4.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (isotherm, closed form, rinse column, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (three digitised figures, the check values and the corner table computed offline, each with a provenance sidecar).
