# C2.30: Ammonia cracking in a plug-flow reactor: what the gas expansion does to a fitted rate constant

First-order ammonia decomposition in an isothermal plug-flow reactor whose gas expands. The page fits the 16 high conversions that Chellappa, Fischer and Thomson (2002) print, with and without the expansion, and shows what the choice does to the rate constant and to the catalyst mass. A second section puts the Temkin-Pyzhev law of Di Carlo, Vecchione and Del Prete (2014) in the same reactor.

- **Structures:** `S2` (steady plug flow, marched in space)
- **References:** A. S. Chellappa, C. M. Fischer and W. J. Thomson, Appl. Catal. A: General 227, 231-240 (2002), doi `10.1016/s0926-860x(01)00941-3`. A. Di Carlo, L. Vecchione and Z. Del Prete, Int. J. Hydrogen Energy 39, 808-814 (2014), doi `10.1016/j.ijhydene.2013.10.110`. The plug-flow equation with a constant expansion factor is Eq. 21 of O. Levenspiel, Chemical Reaction Engineering, 3rd ed. (1999), p. 103.
- **Data:** Table 3 of the 2002 paper as printed; its Figs. 1 to 4 and Figs. 2 to 5 of the 2014 paper, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

One mole of ammonia gives two moles of gas when it is cracked, so the gas expands along the reactor, and the common plug-flow formula `1 - X = exp(-k W/F)` (`X` conversion, `k` rate constant, `W/F` catalyst mass per ammonia fed) leaves that out. **Counting the expansion makes the rate constant fitted to the data of Chellappa, Fischer and Thomson (2002) 1.6 <!-- claim: k_ratio --> times larger, while the fit to their 16 conversions above 80 % stays equally good.** So a good fit at high conversion does not show which reactor equation belongs to a constant; at lower conversions the paper's figures do tell the two apart, if the rate is first order in ammonia. Look up the equation before you use a printed constant: a constant from one equation in the other changes the catalyst mass by a factor of 1.5 <!-- claim: mass_mixed_80 --> (at 80 % conversion) to 1.8 <!-- claim: mass_mixed_995 --> (at 99.5 %), while each constant in its own equation gives the same mass within 16 %. The pressure of each run, between 0.96 and 2.0 bar, is not printed and 1 bar is assumed here, so these runs fix only the product of rate constant and pressure.

- **The fits.** At 620 °C the constants are 1.05 <!-- claim: k_plain --> and 1.67 <!-- claim: k_exp --> mol/(g h), with root mean square errors of 0.036 <!-- claim: rms_plain --> and 0.034 <!-- claim: rms_exp --> in the conversion. The paper reports gas analyses "typically within ±5% of each other" (p. 236), so these runs cannot rank the two.
- **The printed table uses the plain equation.** It returns 32 <!-- claim: entries_matched --> of the 32 calculated conversions of Table 3 within the rounding of the printed inputs; with expansion at 1 bar none comes back.
- **The unprinted pressure.** With Eq. 16 of the paper, 5 <!-- claim: off_own --> of 16 runs are more than 5 % off in the paper's own equation; with the expansion 13 <!-- claim: off_p1 --> at 1 bar, 5 <!-- claim: off_p2 --> at 1.2 bar and 3 <!-- claim: off_p3 --> at 1.43 bar. With a pressure of its own in the printed range every run can be met within 5 %.
- **Lower conversions (DIGITISED, 68 points).** First order has an rms of 0.072 <!-- claim: rms_plain_68 --> without and 0.053 <!-- claim: rms_exp_68 --> with expansion. This decides only for a first-order rate at one common pressure: without expansion, a rate of order 1.5 fits as well, and the Temkin-Pyzhev form fits better than either, with or without expansion.
- **The 2014 constant.** The pre-exponential factor is printed as `1.5e-9` mol m⁻³ s⁻¹ in four places, which gives no conversion. With the exponent +9 and pressures in bar the law gives a conversion of 0.140 <!-- claim: x_bar --> at 400 °C, 10 bar and 2400 h⁻¹, where 80.8 % was measured and the authors' own model point (DIGITISED) stands at 86.7 %. Read in kilomoles with pressures in pascal it gives 0.878 <!-- claim: x_pa_10 --> and comes within 1.5 points of both model points of Fig. 5 that lie off equilibrium. That is a possibility, not a correction.
- **Conflicts inside the 2002 paper.**
  - "all but one data point within 5% of the experimental values" (p. 239): by Table 3 itself, 5 <!-- claim: off_own --> of 16 runs are further off.
  - The text introduces Table 3 as "all experimental conditions" with a conversion of 80 % or more (p. 238), while Fig. 3 (p. 236) shows three more such runs at 600 °C. With them the factor between the constants is 1.596 <!-- claim: k_ratio_19 -->.
  - The two runs at 540 °C stand at W/F 56.89 and 40.63 in Table 3 and near 51.5 and 36.7 in Fig. 2.
  - The ammonia pressures are 50 to 780 Torr in the abstract and 100 to 780 Torr on pp. 234 and 237.
- **Limits.** Constant temperature and pressure along the bed are assumed. The comparison concerns the reactor equation, not the quality of the authors' constant, which returns their table with their equation. The paper does not mention the change in the number of moles.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, fits, Temkin-Pyzhev quadrature, the finite-volume `Bed` in pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed table, four digitised data sets and the check values, each with a provenance sidecar).
