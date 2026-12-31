# D3.12: Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells

A bed of pine bark is lit on top and fed with air from below; the flame travels down, against the air. The page solves a one-dimensional front model with the front speed as an unknown and asks what the measured speed and the measured bed temperature behind the flame tell about the heat that the tube wall takes.

- **Structures:** `S5`, `S7`, `S10`, `S4`
- **Reference:** F. V. Tinaut, A. Melgar, J. F. Pérez, A. Horrillo, Fuel Processing Technology 89, 1076-1089 (2008), doi `10.1016/j.fuproc.2008.04.010` (journal page = PDF page + 1075). Works that the paper cites were not consulted. Mahapatra, Kumar and Dasappa (2016), Fuel Process. Technol. 145, 76-89, is a later packed-bed front model with a wall coefficient; it was not read for this page.
- **Data:** Figs. 4 to 8 (measured points, digitised, tier 4) and one height of the computed curves of Fig. 10; independent check values; the page's own scan of refits (`make_scan.py`). Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The speed of a flame in a packed bed does not tell how much heat the tube wall takes; the cooling of the bed behind the flame tells more.** In a `50 mm` tube fed with `0.10 m/s` of air, the flame moved down a bed of `9 mm` bark at `13.5 mm/min` (Tinaut et al. 2008). A one-dimensional model of the front meets that speed with no heat to the wall and also with 43 % <!-- claim: share_strong --> of the heat lost to it, but `145 mm` behind the flame these two put the bed at 1142 <!-- claim: T145_none --> and 657 <!-- claim: T145_strong --> K, where the thermocouples read about `900 K`. Fitted to the speed and that reading, the wall takes about a quarter of the heat with the base inputs of this page. The paper does not print all inputs: over the other values tried here, with the heat transfer from gas to particles inside the range that the paper names, the share runs from 6 % <!-- claim: share_low --> to 48 % <!-- claim: share_high -->, so the reading asks for some heat loss but does not fix its size.

- **Against the message.** The other eight speeds favour the fit without wall loss: rms of ln(speed ratio) 0.100 <!-- claim: rms_lnV_none -->, against 0.303 <!-- claim: rms_lnV_both --> for the fit to speed and temperature. But it is 230 <!-- claim: rms_T_none --> K (rms) off in the other seven bed temperatures, the other fit 70 <!-- claim: rms_T_both --> K.
- **What it rests on.** With a gas-to-particle heat transfer below `0.02` of the correlation, the low end of the paper's range, a fit without loss can meet the bed temperature as well. At C4 (`15 mm`, `0.15 m/s`) it lies at the edge of the measured band.
- **Gasification** cools the bed by 97 <!-- claim: cooling_900 --> K/m at `900 K`, an upper estimate by hand (140 <!-- claim: cooling_900_gas --> with the computed gas); measured: 692 <!-- claim: slope_fig4 --> K/m.
- **What the paper says.** It names the wall as the main cause of the cooling (p. 1085, of its model), without a number. Its own profile has lost 0.39 <!-- claim: paper_left_share --> of the heat 30 mm behind the flame.
- **Limits.** The fitted curve is too hot near the flame and too cold far behind it. The paper prints no void fraction, wall coefficient, radiation coefficient or inlet temperature: its model is not rebuilt. Sensors sit `5 mm` from the wall.
- **Oddities in print.** Fig. 5b and 5c are the same panel; Stefan-Boltzmann constant; biomass symbol in the rate of R-c1.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (front model, fits, hand balances), `make_scan.py` (writes `data/scan.csv`, about ten minutes), `test_model.py`, `data/`.
