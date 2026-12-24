# J3.22: Gupta, Gattrell and MacDougall (2006): slow reactions of CO2 set the pH and the CO2 at a cathode in bicarbonate

The page rebuilds a model of the boundary layer at a copper cathode that reduces CO2 in KHCO3 solution, steady and with a pulsed current, places the result between two closed-form limits, and adds the reaction of CO2 with water that the paper leaves out.

- **Structures:** `S3` (steady 1-D boundary-value problem), `S4` (its transient)
- **Reference:** N. Gupta, M. Gattrell and B. MacDougall, J. Appl. Electrochem. 36(2), 161-172 (2006), doi `10.1007/s10800-005-9058-y`. The rate constant of CO2 with water is from L.-C. Weng, A. T. Bell and A. Z. Weber, Phys. Chem. Chem. Phys. 20, 16973-16984 (2018), Table 1.
- **Data:** Figs. 6, 8 and 10 of the paper, DIGITISED model curves (tier 4), and independent check values. Each file has a provenance sidecar. The paper compares with no measured pH or CO2.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Gupta, Gattrell and MacDougall (2006) computed the pH and the CO2 left at a copper cathode in bicarbonate solution with one slow step, the reaction of CO2 with hydroxide, and left out its reaction with water. In `0.5 M` KHCO3 at `50 A/m²` and a layer of `0.1 mm` the slow step leaves 0.0247 <!-- claim: base_co2 --> M CO2 at the electrode, between 0.0052 <!-- claim: equilibrium_co2 --> M with all reactions at equilibrium and 0.0302 <!-- claim: none_co2 --> M if CO2 did not react. The reaction with water, added with the rate constant of Weng et al. (2018), changes this little (0.0230 <!-- claim: water_co2 --> M). But it is the faster of the two below pH 8.8 <!-- claim: crossover_pH -->, and in the paper's pulse it sets the pH while the cathode rests: `5 s` after the current stops, the computed pH is 6.9 <!-- claim: water_rest_pH --> instead of 8.3 <!-- claim: pulse_rest_pH -->. No measurement on this page tests that.**

- **The rest depends on the pulse.** In `0.5 M` instead of `0.1 M` the water route lowers the pH after the rest by 0.32 <!-- claim: rest_drop_half_molar -->; the page lists other cases.
- **Two printed inputs.** The drawn results follow when Eq. 16 counts the hydroxide made with hydrogen (reaction 14) and the coefficients that Table 2 (p. 164) lists for bicarbonate and carbonate are interchanged, as in Weng et al. The largest pH gap on Fig. 6a is 1.05 <!-- claim: fig6a_as_printed --> as printed, 0.195 <!-- claim: fig6a_with_hydrogen --> with hydrogen counted and 0.031 <!-- claim: fig6a_gap --> with both.
- **The assumed rate constant of the carbonate reaction** (`1e8`, "assumed" in Table 1), fitted, brings Figs. 6a and 6b within 0.015 <!-- claim: fig6_fitted_corrected -->. With the printed order the largest gap stays 0.195 <!-- claim: fig6_fitted_printed -->.
- **Other misprints.** Table 1 writes the reverse constant of reaction (4) as k1f/K2, but its value is k2f/K2. P. 171 names Table 2 for the product distribution of Table 3. Fig. 11 draws other pulse values than the text of p. 171.
- **Limits.** The reference viscosity is not printed and is CHOSEN; the temperature of the added rate constant is not checked; migration is left out of the main results.
- **A missed window.** The last mesh order is 2.32 <!-- claim: grid_order -->; the plan had set `1.8` to `2.2`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the layer in pymrm, the pulse, the limits, the second route, the fits and the studies for the break table), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
