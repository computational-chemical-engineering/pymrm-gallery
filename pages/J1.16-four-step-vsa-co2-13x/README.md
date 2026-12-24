# J1.16: Four-step VSA for CO2 on zeolite 13X: pump and compressor efficiency decide whether to compress the feed

Haghpanah et al. (2013) optimised a four-step vacuum swing cycle that captures CO2 from dry flue gas on zeolite 13X, a porous solid that binds CO2 more strongly than nitrogen. The page rebuilds their non-isothermal column in pymrm, finds its cyclic steady state by Newton's method on the whole cycle, holds it against their printed results, and gives compressor and vacuum pump their own efficiencies.

- **Structures:** `S4`, `S5`, `S7` (transient column, sharp fronts, gas and adsorbed phase coupled)
- **Reference:** R. Haghpanah, A. Majumder, R. Nilam, A. Rajendran, S. Farooq, I. A. Karimi and M. Amanullah, Ind. Eng. Chem. Res. 52(11), 4249-4265 (2013), doi `10.1021/ie302658y`. Second sources: S. Krishnamurthy et al., AIChE J. 60(5), 1830-1842 (2014), doi `10.1002/aic.14435` (pilot plant); B. J. Maring and P. A. Webley, Int. J. Greenhouse Gas Control 15, 16-31 (2013), doi `10.1016/j.ijggc.2013.01.009` (the recommendation not to compress), with its corrigendum, 29, 279-280 (2014), doi `10.1016/j.ijggc.2014.08.005` (specific work in three figures, not used here); R. Haghpanah et al., AIChE J. 59(12), 4735-4748 (2013), doi `10.1002/aic.14192` (one number).
- **Data:** Tables 4 and 6 of the 2013 paper and Table 2 of the pilot-plant paper (tier 2); points read from three figures, DIGITISED (tier 4); three files of runs made offline for the page; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Carbon dioxide can be taken out of dried flue gas with zeolite 13X in a cycle that adsorbs near atmospheric pressure and desorbs under a deep vacuum. Compressing the gas a little first allows a milder vacuum, but Haghpanah et al. (`2013`) find that it costs more energy and Maring and Webley (`2013`) do not recommend it, each with one efficiency for compressor and vacuum pump. **For dry gas with `15 %` CO2 and `90 %` purity and recovery, the cycle without compression needs less energy as long as the vacuum pump is more than about half as efficient as the compressor.** Beside a compressor of `72 %` and if equally efficient at both vacuum levels, pumps of `50` to `70 %`, the range quoted for typical vacuum systems, are above that limit; at `50 %`, compressing to `1.47 bar` costs about 7 <!-- claim: gap50 --> % more. On the same terms, at the `30 %` that Krishnamurthy et al. (`2014`) derived for two small pilot-plant pumps, the two routes differ by less than 5 <!-- claim: tie30 --> % in the page's model, and which one is cheaper depends on the designs compared.

- **What is compared.** The basic four-step cycle at `25 °C`, once down to `0.017 bar`, once compressed and down to `0.024 bar`. Only energy counts; Haghpanah et al. add that `0.02 bar` may be difficult to reach in a real plant and that compression allows a smaller one.
- **How sharp the limit is.** Both cost the same at a ratio of 0.51 <!-- claim: turn_ratio -->; other assumptions and the printed optima give `0.4` to `0.6`. If the pump is a tenth better at the milder vacuum, the ratio is 0.70 <!-- claim: turn_better -->: `50 %` gives a tie, and at `30 %` compression is 10.9 <!-- claim: better30 --> % cheaper.
- **Other gas.** For the same designs the ratio is `0.42` with `12 %` CO2 and `0.66` with `20 %`. Drying is not counted.
- **The `30 %`** is calculated work over measured electricity, all losses included. Runs give 0.245 <!-- claim: pilot_low --> to 0.404 <!-- claim: pilot_high -->.
- **The model** deviates by -2.5 <!-- claim: t6_low --> to 8.6 <!-- claim: t6_high --> % (rms 5.1 <!-- claim: t6_rms --> %) from seven printed energies. With the printed tortuosity it does not reproduce the printed results; new designs with it make compression 7.5 <!-- claim: reopt_saving30 --> % cheaper at `30 %`.
- **A cheaper cycle.** Refilling with nitrogen-rich gas from a second bed needs at most 314.5 <!-- claim: lpp30 --> kWh/t at `30 %`, less than both.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the column, the cyclic steady state, the energy arithmetic with `compare_routes`, the pilot-plant arithmetic, and the scores used by the claims and their break rows), `test_model.py`, `data/` (tables, digitised points, offline runs and check values, each with a provenance sidecar).
