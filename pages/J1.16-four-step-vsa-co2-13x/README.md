# J1.16: Four-step VSA for CO2 on zeolite 13X: the vacuum pump decides whether to compress the feed

Haghpanah et al. (2013) optimised a four-step vacuum swing cycle that captures CO2 from dry flue gas on zeolite 13X, a porous solid that binds CO2 more strongly than nitrogen. The page rebuilds their non-isothermal column in pymrm, finds its cyclic steady state by Newton's method on the whole cycle, holds it against their printed results, and gives compressor and vacuum pump their own efficiencies.

- **Structures:** `S4`, `S5`, `S7` (transient column, sharp fronts, gas and adsorbed phase coupled)
- **Reference:** R. Haghpanah, A. Majumder, R. Nilam, A. Rajendran, S. Farooq, I. A. Karimi and M. Amanullah, Ind. Eng. Chem. Res. 52(11), 4249-4265 (2013), doi `10.1021/ie302658y`. Second sources: S. Krishnamurthy et al., AIChE J. 60(5), 1830-1842 (2014), doi `10.1002/aic.14435` (pilot plant); B. J. Maring and P. A. Webley, Int. J. Greenhouse Gas Control 15, 16-31 (2013), doi `10.1016/j.ijggc.2013.01.009` (the same advice); R. Haghpanah et al., AIChE J. 59(12), 4735-4748 (2013), doi `10.1002/aic.14192` (one number).
- **Data:** Tables 4 and 6 of the 2013 paper and Table 2 of the pilot-plant paper (tier 2); points read from three figures, DIGITISED (tier 4); three files of runs made offline for the page; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Carbon dioxide can be taken out of dried flue gas with zeolite 13X in a cycle that adsorbs near atmospheric pressure and desorbs under a deep vacuum. Compressing the flue gas a little first allows a milder vacuum, but two groups advise against it (Haghpanah et al. `2013`; Maring and Webley `2013`), each with one efficiency for compressor and vacuum pump alike. **For dry gas with `15 %` CO2, the cycle without compression needs less energy as long as the vacuum pump is more than about half as efficient as the compressor.** Beside a compressor of `72 %` the advice therefore holds for vacuum systems of `50` to `70 %`, the range quoted for typical ones; at `50 %`, compressing to `1.47 bar` costs about 7 <!-- claim: gap50 --> % more. At `30 %`, which the first group derived from the measured power of the two small pumps of its pilot plant, the two routes differ by less than 5 <!-- claim: tie30 --> % in the page's model, and which one is cheaper depends on the designs compared.

- **Conditions.** Dry gas at `25 °C`, purity and recovery of `90 %`, the basic four-step cycle, constant efficiencies, energy only. Compression also allows a smaller plant (p. 4261).
- **The turning ratio.** Two designs, vacuum only and compression to `1.47 bar`, cost the same at 0.51 <!-- claim: turn_ratio -->; over all readings and the printed optima at about `0.4` to `0.6`. The pump has one efficiency at both evacuation pressures, `0.017` and `0.024 bar`. If it is a tenth better at the milder one, the ratio becomes 0.70 <!-- claim: turn_better -->.
- **Other gas.** For these designs, not optimised again, the ratio is `0.42` with `12 %` CO2 and `0.66` with `20 %`. With `20 %` a pump of `50 %` is too close to call.
- **Water.** Real flue gas is wet; water takes the place of CO2 on 13X. Drying energy is not counted.
- **The `30 %`.** It is the ideal work of the authors' model over measured electricity, motor and part-load losses included; the runs give 0.245 <!-- claim: pilot_low --> to 0.404 <!-- claim: pilot_high -->.
- **The model.** Its energies for seven printed optima deviate by -2.5 <!-- claim: t6_low --> to 8.6 <!-- claim: t6_high --> %, rms 5.1 <!-- claim: t6_rms --> %. The two designs come from a local search: their step times lie on the bounds of Table 5 of the paper, their evacuation pressures below them.
- **A better cycle.** With two coupled beds, pressurisation with the light product needs at most 314.5 <!-- claim: lpp30 --> kWh/t at `30 %`, less than either route.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the column, the cyclic steady state, the energy arithmetic with `compare_routes`, the pilot-plant arithmetic, and the scores used by the claims and their break rows), `test_model.py`, `data/` (tables, digitised points, offline runs and check values, each with a provenance sidecar).
