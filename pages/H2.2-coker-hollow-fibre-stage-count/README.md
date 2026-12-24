# H2.2: Coker, Freeman and Fleming (1998): stage count and dew point in a hollow-fibre module

Humid air is separated in a counter-current hollow-fibre module with a permeate purge. The paper computes the module as a row of mixed stages. The page solves the same stages and their plug-flow limit with one model and compares dew point, membrane area and purge.

- **Structures:** `S7` (two coupled 1-D streams), `S10` (counter-current contact)
- **Reference:** D. T. Coker, B. D. Freeman and G. K. Fleming, AIChE J. 44(6), 1289-1302 (1998), doi `10.1002/aic.690440607` (journal page = PDF page + 1288). Vapour pressure of water: D. M. Murphy and T. Koop, Q. J. R. Meteorol. Soc. 131, 1539-1565 (2005), Eqs. 7 and 10.
- **Data:** Tables 1 and 2 and four dew points printed in the text (tier 2); Figs. 6, 8 and 10, DIGITISED (tier 4); independent check values. All of the paper's results are simulations. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Coker, Freeman and Fleming (1998) compute a hollow-fibre membrane module as a row of mixed stages and give a rule for how many to take. For drying air the rule gives `100`, their minimum, and that is fine enough for the nitrogen purity but too coarse for the dew point. Compared with plug flow, which the paper assumes, `100` stages ask for 0.3 <!-- claim: excess_n2_0 --> to 0.4 <!-- claim: excess_n2_5 --> % more membrane area for the same feed to reach `86 %` nitrogen, but for 8 <!-- claim: excess_dew40_0 --> to 9 <!-- claim: excess_dew40_10 --> % more to reach a dew point of `-40 °C`, with `0` to `10 %` of the dry gas used as purge. At `86 %` nitrogen without purge the dew point is -49 <!-- claim: dew_stages_1000_0 --> °C on `100` stages and -62 <!-- claim: dew_plug_1000_0 --> °C in plug flow. The rule limits the change of mole fraction per stage, and water is a trace component; so for a trace component double the number of stages until its logarithm no longer changes, or use a second-order scheme.** (Water permeance `1,000 GPU`.)

- **Purge.** For `-40 °C` at `84 %` nitrogen, `100` stages ask for 6.1 <!-- claim: purge_stages --> % purge, plug flow for 4.8 <!-- claim: purge_plug --> %.
- **Printed dew points.** At exactly `86 %` nitrogen, `100` stages is nearer than plug flow at 4 <!-- claim: printed_nearer --> of `4` printed values (rms 4.2 <!-- claim: printed_rms_stages --> against 13.9 <!-- claim: printed_rms_plug --> K). The verdict turns for a purity 0.23 <!-- claim: flip_nearest --> to 0.67 <!-- claim: flip_farthest --> points lower than the label, whose rounding is `0.5`. One value is missed by 7.5 <!-- claim: printed_worst_stages --> K; the cause is not established.
- **Two figures disagree.** Fig. 6 follows `100` stages at every purity, Fig. 8 at `10 bar` the stages of the rule. At `99 %` nitrogen without purge, which both show, they differ by 0.58 <!-- claim: common_case_gap --> points of recovery.
- **In mole fraction the authors' statement on grid independence (p. 1293) holds for the runs of Fig. 10:** the water fraction moves by at most 8.0e-5 <!-- claim: xw_shift_max -->. The relative rule that cures the dew point is their own suggestion (p. 1294).
- **Slips in print:** below Eq. 21 the stage length is given as L/N_f for L/N (p. 1293), and the flow in that equation has to be the flow per fibre.
- **Limits.** The paper prints no stage number for any figure and no dew-point formula. Viscosity and the phase and pressure of the dew point are CHOSEN. Plug flow is an assumption, not a measured module.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm module, the integration of the plug-flow limit, the studies), `test_model.py`, `data/` (three digitised figures and the check values, each with a provenance sidecar).
