# J3.22: Gupta, Gattrell and MacDougall (2006): the pH and the CO2 at a cathode in bicarbonate, with the slow reactions of CO2

The page rebuilds a model of the boundary layer at a copper cathode that reduces CO2 in KHCO3 solution, steady and with a pulsed current, places the CO2 at the electrode between two closed-form limits, and adds the reaction of CO2 with water that the paper leaves out.

- **Structures:** `S3` (steady 1-D boundary-value problem), `S4` (its transient)
- **Reference:** N. Gupta, M. Gattrell and B. MacDougall, J. Appl. Electrochem. 36(2), 161-172 (2006), doi `10.1007/s10800-005-9058-y`. The rate constant of CO2 with water is from L.-C. Weng, A. T. Bell and A. Z. Weber, Phys. Chem. Chem. Phys. 20, 16973-16984 (2018), Table 1.
- **Data:** Figs. 6, 8 and 10 of the paper, DIGITISED model curves (tier 4), and independent check values. Each file has a provenance sidecar. The paper compares with no measured pH or CO2.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A cathode that reduces CO2 in bicarbonate solution makes hydroxide, which raises the pH at its surface and uses up part of the CO2 there. Gupta, Gattrell and MacDougall (2006) computed both with one slow step, the reaction of CO2 with hydroxide, and left out the reaction of CO2 with water as negligible above pH `7.4`. This page adds it with the rate constant of Weng et al. (2018); it is then the faster of the two below pH 8.8 <!-- claim: crossover_pH -->. After the current of the paper's pulse stops (`0.1 M` KHCO3, a layer of `0.1 mm`, `5 s` at `50 A/m2`), the computed pH comes back to within `0.3` of the bulk value in 4.0 <!-- claim: return_water_s --> s instead of 10.5 <!-- claim: return_paper_s --> s; at the end of the paper's `5 s` rest it is 6.9 <!-- claim: water_rest_pH --> instead of 8.3 <!-- claim: pulse_rest_pH -->. In stronger solutions the pH at the end of that rest changes less, and no measurement on this page tests these results.**

The 10.5 <!-- claim: return_paper_s --> s needs a longer rest than the paper's; both times depend strongly on the thickness of the layer.

- **Steady state.** In `0.5 M` KHCO3 at `50 A/m²` and `0.1 mm` the paper's scheme leaves 0.0247 <!-- claim: base_co2 --> M CO2 at the electrode, between 0.0052 <!-- claim: equilibrium_co2 --> M (all reactions at equilibrium) and 0.0302 <!-- claim: none_co2 --> M (CO2 does not react). With the water reaction it is 0.0230 <!-- claim: water_co2 --> M.
- **Other cases.** On Fig. 8 below `14 A/m²` the water reaction lowers the steady pH by 0.16 <!-- claim: fig8_drop_small_min --> to 0.60 <!-- claim: fig8_drop_small_max -->; in `0.5 M` KHCO3 it lowers the pH after the `5 s` rest by 0.32 <!-- claim: rest_drop_half_molar -->.
- **Two printed inputs are corrected.** Eq. 16 leaves out the hydroxide made with hydrogen; Table 2 has the diffusion coefficients of bicarbonate and carbonate in the opposite order to Weng et al. The largest gap to Fig. 6a is 1.05 <!-- claim: fig6a_as_printed --> pH as printed, 0.195 <!-- claim: fig6a_with_hydrogen --> with hydrogen counted and 0.031 <!-- claim: fig6a_gap --> with both.
- **What they explain.** Figs. 6a, 8 and 10 follow within 0.05 <!-- claim: drawn_gap --> pH at the CHOSEN reference viscosity `1.003 mPa s`; with `0.890 mPa s` (water at `25 °C`) Fig. 6a is missed by 0.38 <!-- claim: fig6a_water_viscosity -->. Fig. 6b also needs another rate constant of the carbonate reaction, or depends on the mesh. Fitted, that constant brings Fig. 6 within 0.015 <!-- claim: fig6_fitted_corrected -->, but not with Table 2 as printed (0.195 <!-- claim: fig6_fitted_printed -->).
- **Limits.** The added rate constant's temperature is unchecked; migration is left out.
- **Mesh.** The steady case agrees with an independent solution within 0.001 <!-- claim: colloc_gap_pH --> pH; the last mesh order, 2.32 <!-- claim: grid_order -->, misses the planned `1.8` to `2.2`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the layer in pymrm, the pulse, the limits, the second route, the fits and the studies for the break table), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
