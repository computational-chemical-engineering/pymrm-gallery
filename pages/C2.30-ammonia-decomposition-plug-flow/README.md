# C2.30: Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant

First-order ammonia decomposition in an isothermal plug-flow reactor whose gas expands. The page fits the 16 high conversions that Chellappa, Fischer and Thomson (2002) print, with and without the expansion, and shows what the choice does to the rate constant and to the catalyst mass. A second section puts the Temkin-Pyzhev law of Di Carlo, Vecchione and Del Prete (2014) in the same reactor.

- **Structures:** `S2` (steady plug flow, marched in space)
- **References:** A. S. Chellappa, C. M. Fischer and W. J. Thomson, Appl. Catal. A: General 227, 231-240 (2002), doi `10.1016/s0926-860x(01)00941-3`. A. Di Carlo, L. Vecchione and Z. Del Prete, Int. J. Hydrogen Energy 39, 808-814 (2014), doi `10.1016/j.ijhydene.2013.10.110`. The plug-flow equation with a constant expansion factor is Eq. 21 of O. Levenspiel, Chemical Reaction Engineering, 3rd ed. (1999), p. 103.
- **Data:** Table 3 of the 2002 paper as printed; its Figs. 1 to 4 and Figs. 2 to 5 of the 2014 paper, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

One mole of ammonia gives two moles of gas when it is cracked, so the products dilute the ammonia along the reactor more than the common plug-flow formula `1 - X = exp(-k W/F)` assumes (`X` conversion, `k` rate constant, `W/F` catalyst mass per ammonia fed). **For a rate proportional to the ammonia pressure, at an assumed 1 bar, counting this expansion makes the rate constant fitted to the conversions above 80 % of Chellappa, Fischer and Thomson (2002) 1.6 <!-- claim: k_ratio --> times larger, while the fit to the conversions stays equally good.** So a good fit at high conversion does not show which reactor equation a constant belongs to: find that out before you size a reactor with it. At 1 bar, the larger constant in the common formula gives a reactor meant for 99.5 % conversion 1.8 <!-- claim: mass_mixed_995 --> times too little catalyst, and it would reach about 96 <!-- claim: reach_995_pct --> %. Keep to the pressure of the measurements as well, or correct for it: the rate rises with the pressure, the common formula contains none, and the paper prints only the range, 0.96 to 2.0 bar.

- **Pressure.** The constant of the equation with expansion is per bar of ammonia; the constant of the common formula contains the pressure of its runs. If the runs were at 1.3 bar, the factor between the two would be 1.2 <!-- claim: k_ratio_13 --> and not 1.6. The runs cannot tell: at one common pressure they fix only the product of constant and pressure.
- **Fits.** The root mean square error of the conversions is 0.036 <!-- claim: rms_plain --> with the common formula and 0.034 <!-- claim: rms_exp --> with expansion. Judged by the logarithm of the constants, the common formula is better by a factor of 1.2 <!-- claim: lnk_rms_ratio -->.
- **The paper.** It integrates a rate per bar of ammonia (Eq. 13) to the common formula with the same constant (Eqs. 14 and 15). That holds only without expansion and at 1 bar.
- **Lower conversions (DIGITISED) do not settle it.** At one common pressure a first-order rate fits the 68 points better with expansion, 0.053 <!-- claim: rms_exp_68 --> against 0.072 <!-- claim: rms_plain_68 -->. But a rate of order 1.5 in the common formula fits them as well, and with a pressure of its own for each run, inside the printed range, the first-order common formula meets all 41 <!-- claim: n_hot --> points from 560 °C up.
- **Second rate law (Di Carlo et al., 2014).** Its printed constant, `1.5e-9`, gives no conversion at all. The page shows one possible reading, which only one run can test.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, Temkin-Pyzhev quadrature, the finite-volume `Bed` in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed table, four digitised data sets and the check values, each with a provenance sidecar).
