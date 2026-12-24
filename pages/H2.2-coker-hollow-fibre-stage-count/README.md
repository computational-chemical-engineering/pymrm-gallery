# H2.2: Coker, Freeman and Fleming (1998): stage count and dew point in a hollow-fibre module

Humid air is separated in a counter-current hollow-fibre module with a permeate purge. The paper computes the module as a row of mixed stages. The page solves the same stages and their plug-flow limit with one model and compares dew point, membrane area and purge.

- **Structures:** `S7` (two coupled 1-D streams), `S10` (bore pressure solved together with the flows)
- **Reference:** D. T. Coker, B. D. Freeman and G. K. Fleming, AIChE J. 44(6), 1289-1302 (1998), doi `10.1002/aic.690440607` (journal page = PDF page + 1288). Vapour pressure of water: D. M. Murphy and T. Koop, Q. J. R. Meteorol. Soc. 131, 1539-1565 (2005), Eqs. 7 and 10.
- **Data:** Tables 1 and 2 and four dew points printed in the text (tier 2); Figs. 6, 8 and 10, DIGITISED (tier 4); independent check values. All of the paper's results are simulations. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Coker, Freeman and Fleming (1998) compute a hollow-fibre membrane module as a row of mixed stages and give a rule for their number. For their air-drying runs the rule gives `100`, which is fine enough for the nitrogen purity but too coarse for the dew point: at a water permeance of `1,000 GPU`, with or without purge, those stages ask for 8 <!-- claim: excess_dew40_0 --> to 9 <!-- claim: excess_dew40_10 --> % more membrane area than plug flow to reach a dew point of `-40 °C` (over ice, at the residue pressure), and for only 0.3 <!-- claim: excess_n2_0 --> to 0.4 <!-- claim: excess_n2_5 --> % more to reach `86 %` nitrogen. The rule limits the change of mole fraction per stage, which says little about a trace component such as water, whose dew point follows the logarithm of that fraction. The authors name a remedy themselves, a limit relative to the feed fraction; a second-order scheme needs far fewer cells. The comparison is between simulations, and plug flow is the ideal: concentration polarisation and uneven flow would make a real module wetter.**

Areas are per unit of feed; per unit of dry product the `-40 °C` extra is about 10 <!-- claim: product_dew40_0 --> %.

- **Dew point.** At `86 %` nitrogen without purge: -49 <!-- claim: dew_stages_1000_0 --> °C on `100` stages, -62 <!-- claim: dew_plug_1000_0 --> °C in plug flow. The paper prints `-41.6 °C`, 7.5 <!-- claim: printed_worst_stages --> K from the first; cause not established.
- **Purge.** For `-40 °C` at `84 %` nitrogen, `100` stages ask for 6.1 <!-- claim: purge_stages --> % purge, plug flow for 4.8 <!-- claim: purge_plug --> %.
- **Printed dew points.** At exactly `86 %`, `100` stages beats plug flow at 4 <!-- claim: printed_nearer --> of `4` (rms 4.2 <!-- claim: printed_rms_stages --> against 13.9 <!-- claim: printed_rms_plug --> K). Not a selection of `100`: `800` stages are also nearer at 4 <!-- claim: printed_nearer_800 --> (rms 12.4 <!-- claim: printed_rms_800 --> K). Within the label's rounding, `0.5` points, this holds at `1,000 GPU` only.
- **Stage number.** The paper prints none for any figure; it says "Most simulation results were obtained using N = 100" (p. 1293). Fig. 6 follows `100` stages, Fig. 8 at `10 bar` the rule's; in their shared case they differ by 0.58 <!-- claim: common_case_gap --> points.
- **Grid independence.** The authors' statement (p. 1293) holds in mole fraction: in Fig. 10's runs water moves at most 8.0e-5 <!-- claim: xw_shift_max -->.
- **Slips:** stage length below Eq. 21 is L/N, not L/N_f (p. 1293); Eq. 21's flow is per fibre.
- **Limits.** The 8 <!-- claim: excess_dew40_0 --> to 9 <!-- claim: excess_dew40_10 --> % assume `1,000 GPU` and ice at residue pressure. Over liquid water: 7.8 <!-- claim: excess_liquid_0 --> and 8.6 <!-- claim: excess_liquid_10 --> %; dew point at `1 bar`: 5.7 <!-- claim: excess_bar_0 --> and 6.3 <!-- claim: excess_bar_10 --> %; `350 GPU`: 5.9 <!-- claim: excess_gpu350_0 --> and 6.4 <!-- claim: excess_gpu350_10 --> % (`0` and `10 %` purge). Viscosity and the dew-point phase, pressure and formula are CHOSEN.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm module, the integration of the plug-flow limit, the studies), `test_model.py`, `data/` (three digitised figures and the check values, each with a provenance sidecar).
