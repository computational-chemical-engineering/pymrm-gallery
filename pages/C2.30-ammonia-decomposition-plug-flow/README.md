# C2.30: Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant

First-order ammonia decomposition in an isothermal plug-flow reactor whose gas expands. The page fits the 16 high conversions that Chellappa, Fischer and Thomson (2002) print, with and without the expansion, and shows what the choice does to the rate constant and to the catalyst mass. A second section puts the Temkin-Pyzhev law of Di Carlo, Vecchione and Del Prete (2014) in the same reactor.

- **Structures:** `S2` (steady plug flow, marched in space)
- **References:** A. S. Chellappa, C. M. Fischer and W. J. Thomson, Appl. Catal. A: General 227, 231-240 (2002), doi `10.1016/s0926-860x(01)00941-3`. A. Di Carlo, L. Vecchione and Z. Del Prete, Int. J. Hydrogen Energy 39, 808-814 (2014), doi `10.1016/j.ijhydene.2013.10.110`. The plug-flow equation with a constant expansion factor is Eq. 21 of O. Levenspiel, Chemical Reaction Engineering, 3rd ed. (1999), p. 103.
- **Data:** Table 3 of the 2002 paper as printed; its Figs. 1 to 4 and Figs. 2 to 5 of the 2014 paper, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

One mole of ammonia gives two moles of gas when it is cracked, so the products dilute the ammonia along the reactor more than the common plug-flow formula `1 - X = exp(-k W/F)` assumes (`X` conversion, `k` rate constant, `W/F` catalyst mass per ammonia fed). **For a rate proportional to the ammonia pressure, at an assumed 1 bar, counting this expansion makes the rate constant fitted to the conversions above 80 % of Chellappa, Fischer and Thomson (2002) 1.6 <!-- claim: k_ratio --> times larger, while the fit to the conversions stays equally good.** So a good fit at high conversion does not show which reactor equation a constant belongs to: find that out before you size a reactor with it. At 1 bar, the larger constant in the common formula gives a reactor meant for 99.5 % conversion 1.8 <!-- claim: mass_mixed_995 --> times too little catalyst, and it would reach about 96 <!-- claim: reach_995_pct --> %. Keep to the pressure of the measurements as well, or correct for it and stay well below the equilibrium conversion: a higher pressure speeds up the reaction but lowers that limit.

- **Pressure.** The constant of the equation with expansion is per bar of ammonia; that of the common formula contains the pressure of its runs. At 1.3 bar, inside the printed range of 0.96 to 2.0 bar, the factor would be 1.2 <!-- claim: k_ratio_13 -->, and above about 1.6 bar the constant per bar would be the smaller one.
- **Fits.** The root mean square error of the 16 conversions is 0.036 <!-- claim: rms_plain --> with the common formula and 0.034 <!-- claim: rms_exp --> with expansion. Judged by the logarithm of the constants, the common formula is better by a factor of 1.2 <!-- claim: lnk_rms_ratio -->.
- **The paper** integrates a rate per bar of ammonia (Eq. 13) to the common formula with the same constant (Eqs. 14 and 15), which holds only without expansion and at 1 bar.
- **Lower conversions (DIGITISED) do not settle it.** For a first-order rate at one common pressure the 68 points fit better with expansion, 0.053 <!-- claim: rms_exp_68 --> against 0.072 <!-- claim: rms_plain_68 -->. But the common formula fits as well with order 1.5, and at first order, with a pressure of its own for each run inside the printed range, it meets all 41 <!-- claim: n_hot --> points from 560 °C up.
- **Second rate law (Di Carlo et al., 2014).** Do not use its printed constant, `1.5e-9`, as it stands: it gives no conversion. The page shows one possible reading, tested on one run.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, Temkin-Pyzhev quadrature, the finite-volume `Bed` in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed table, four digitised data sets and the check values, each with a provenance sidecar).
