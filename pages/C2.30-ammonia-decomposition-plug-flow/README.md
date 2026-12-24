# C2.30: Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant

First-order ammonia decomposition in an isothermal plug-flow reactor whose gas expands. The page fits the 16 high conversions that Chellappa, Fischer and Thomson (2002) print, with and without the expansion, and shows what the choice does to the rate constant and to the catalyst mass. A second section puts the Temkin-Pyzhev law of Di Carlo, Vecchione and Del Prete (2014) in the same reactor.

- **Structures:** `S2` (steady plug flow, marched in space)
- **References:** A. S. Chellappa, C. M. Fischer and W. J. Thomson, Appl. Catal. A: General 227, 231-240 (2002), doi `10.1016/s0926-860x(01)00941-3`. A. Di Carlo, L. Vecchione and Z. Del Prete, Int. J. Hydrogen Energy 39, 808-814 (2014), doi `10.1016/j.ijhydene.2013.10.110`. The plug-flow equation with a constant expansion factor is Eq. 21 of O. Levenspiel, Chemical Reaction Engineering, 3rd ed. (1999), p. 103.
- **Data:** Table 3 of the 2002 paper as printed; its Figs. 1 to 4 and Figs. 2 to 5 of the 2014 paper, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

One mole of ammonia gives two moles of gas when it is cracked, so the products dilute the ammonia along the reactor more than the common plug-flow formula `1 - X = exp(-k W/F)` assumes (`X` conversion, `k` rate constant, `W/F` catalyst mass per ammonia fed). **For a rate proportional to the ammonia pressure, and at an assumed pressure of 1 bar, counting this expansion makes the rate constant fitted to the conversions above 80 % of Chellappa, Fischer and Thomson (2002) 1.6 <!-- claim: k_ratio --> times larger, while the fit stays equally good.** So a good fit at high conversion does not show which reactor equation a constant belongs to: find that out before you size a reactor with it. Put the larger constant in the common formula, and a reactor meant for 99.5 % conversion gets 1.8 <!-- claim: mass_mixed_995 --> times too little catalyst and would reach about 96 <!-- claim: reach_995_pct --> %. Keep to the pressure of the measurements as well, or correct for it: the rate rises with the pressure, the common formula contains none, and the paper prints only the range, 0.96 to 2.0 bar.

- **The fits.** At 1.3 bar, say, the factor between the constants would be 1.2 <!-- claim: k_ratio_13 -->.
- **The printed table** uses the plain equation: 32 <!-- claim: entries_matched --> of 32 entries return, none with expansion at 1 bar. The paper does not discuss the change in moles; its Eq. 13 goes with the expansion, its Eq. 14 leaves it out.
- **The unprinted pressure.** In the plain equation 5 <!-- claim: off_own --> of 16 runs are more than 5 % off (3 <!-- claim: off_abs --> if read as 0.05); with expansion 13 <!-- claim: off_p1 --> at 1 bar, 5 <!-- claim: off_p2 --> at 1.2, 3 <!-- claim: off_p3 --> at 1.43. The best common pressure is no estimate: data made at 1, 1.5 and 2 bar return 1.3 <!-- claim: circ_min --> to 1.4 <!-- claim: circ_max --> bar.
- **Lower conversions (DIGITISED).** First order has rms 0.072 <!-- claim: rms_plain_68 --> without and 0.053 <!-- claim: rms_exp_68 --> with expansion, for one common pressure only: with a pressure of its own the plain equation meets all 41 <!-- claim: n_hot --> points from 560 °C. The Temkin-Pyzhev form ties it from 560 °C <!-- claim: iso_temkin_ratio -->; the authors fitted it themselves, yet "there is no hydrogen inhibition" above 520 °C (p. 239).
- **Conflicts in the 2002 paper.** 5 <!-- claim: off_own --> of 16 runs are further than 5 % off ("all but one data point within 5%", p. 239); Table 3 omits three runs of Fig. 3 (factor with them 1.596 <!-- claim: k_ratio_19 -->).
- **The 2014 constant.** Printed as `1.5e-9`, it gives no conversion; with exponent +9, 0.140 <!-- claim: x_bar --> at 400 °C and 10 bar (model point 86.7 %); in kilomoles and pascal 0.878 <!-- claim: x_pa_10 -->, 1.1 <!-- claim: gap_10_pts --> points above: a possibility, not a correction. Only this run tests it; the second model point has no printed condition, and the supplier points none.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, Temkin-Pyzhev quadrature, the finite-volume `Bed` in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed table, four digitised data sets and the check values, each with a provenance sidecar).
