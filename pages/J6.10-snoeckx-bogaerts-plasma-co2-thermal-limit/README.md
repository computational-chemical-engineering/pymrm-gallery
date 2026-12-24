# J6.10: Snoeckx and Bogaerts (2017), the thermal limit on the plasma CO2 plot is for gas that is all heated

Reviews compare plasma reactors for CO2 splitting with a "thermal equilibrium limit" in a plot of energy efficiency against conversion. The page recomputes the limit of Snoeckx and Bogaerts, gives the same limit when a share of the gas is heated, and follows with pymrm what is lost when the heat spreads.

- **Structures:** `S6` (radial spreading along a plug flow), `S10` (chemical equilibrium as algebraic rows)
- **Reference:** R. Snoeckx and A. Bogaerts, Chem. Soc. Rev. 46, 5805-5863 (2017), doi `10.1039/c6cs00066e`
- **Also read:** D. C. M. van den Bekerom et al., Plasma Sources Sci. Technol. 28, 055015 (2019), doi `10.1088/1361-6595/aaf519`, the source of the argument for part-heated gas; V. Vermeiren and A. Bogaerts, J. Phys. Chem. C 124, 18401-18415 (2020), doi `10.1021/acs.jpcc.0c04257`, read from the authors' manuscript; W. Wang et al., Chem. Eng. J. 330, 11-25 (2017), doi `10.1016/j.cej.2017.07.133`, and S. R. Sun et al., J. CO2 Util. 17, 220-234 (2017), both read from the authors' manuscripts; A. J. Wolf et al., Plasma Sources Sci. Technol. 29, 025005 (2020)
- **Data:** thermodynamic coefficients (NASA TM-4513, NASA/TP-2002-211556, and the NIST-JANAF rows of page `D3.8`); Figs. 2, 22c and 24 of the review DIGITISED in part (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Plots of energy efficiency against conversion for plasma splitting of CO2 carry a "thermal equilibrium limit". **The limit in the review of Snoeckx and Bogaerts (2017) is that of gas heated all to one temperature; if only a share of the gas is heated, evenly, and is cooled without loss of CO, the same equilibrium at 1 atm allows 48 <!-- claim: c4_eta --> % at most, at a conversion of 70 <!-- claim: c4_X --> % of that share.** The review says that a gliding arc processes about `20 %` of the gas: with all of that share at 3060 <!-- claim: c6_T --> K and its CO kept, equilibrium gives a conversion of `10 %` at 45 <!-- claim: c6_share_line --> %, where the line stands at 19 <!-- claim: c6_line --> %; if the gas stays in equilibrium while its heat spreads, the same arc falls to 23 <!-- claim: c13_eta_01 --> % once the heat has spread over about a third of the arc's radius. So a point above the line does not by itself show non-equilibrium, and a point higher than 48 <!-- claim: c4_eta --> % needs something beyond this limit: non-equilibrium, O atoms that react with CO2 on cooling, or recovered heat. Van den Bekerom et al. (2019) made this argument for microwave plasmas and Vermeiren and Bogaerts (2020) stated it for gliding arcs in words; this page puts numbers on it in the review's own plot.

- **The published limit.** With O atoms at `1 atm` all eight printed percentages are met within one unit of the last digit, and 6 <!-- claim: c1_rounds --> are the rounded value itself. The review prints neither the pressure nor the species. Its conversions at `2000` and `3500 K` fit 0.914 <!-- claim: c3_lo --> to 1.015 <!-- claim: c3_hi --> atm.
- **The temperature it needs.** The review quotes models with an arc at `1200 K`, and Wang et al. compute at most about `2700 K`, where the same equilibrium converts 23.6 <!-- claim: x_X_2700 --> % of the hot gas at 33.1 <!-- claim: x_eta_2700 --> % efficiency. The example shows what the line does not exclude, not that a gliding arc is that hot. The review's conclusion has other support than the plot.
- **Markers (DIGITISED).** 10 <!-- claim: c8_count --> gliding-arc markers stand above the ceiling: 7 <!-- claim: c8_kim --> of one study and 3 <!-- claim: c8_sun --> calculated ones. The marker nearest to the example, at `11.2 %` and `43.2 %`, is within equilibrium for heated shares from 0.122 <!-- claim: c17_lo --> to 0.263 <!-- claim: c17_hi -->.
- **What moves the ceiling.** It falls with pressure and reaches `45 %` at 12.7 <!-- claim: c9_atm_45 --> atm. If every O atom took an oxygen atom from CO2 on cooling, 63.4 <!-- claim: c10_super_value --> % would be possible at `1 atm`.
- **Spreading (CHOSEN model).** A core with a parabolic enthalpy profile reaches at most 42.3 <!-- claim: s_bowl_0 --> % before any heat spreads. The best even core up to `5000 K` keeps 37.2 <!-- claim: s_best_01 --> % at `D t/rc^2 = 0.1`.
- **Misprints and open points in the review.**
  - The efficiency drawn in Figs. 2 and 24 peaks at `47.3` and `47.2 %`, below the ceiling of the page; the cause is not established.
  - p. 5808: the energy cost at `2000 K`, "~7.9 MJ", does not follow from the inputs printed with it, which give `6.4`; the printed cost at `3500 K` does not follow from its inputs either. The reaction enthalpies `245` and `206 kJ/mol` differ from the thermodynamic data. Origins not established.
  - p. 5832: the caption of Fig. 22 says experimental data, but the series "Sun (Calc.)" is calculated.
- **Limits.** Ideal gases, no recovered heat, no expansion in the spreading model, no reaction kinetics. The page does not decide whether a given reactor is in equilibrium.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (equilibrium, the reuse functions `Gas.ceiling` and `Gas.window`, the pymrm model `HotCore`, the Bessel and Gibbs routes, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (coefficients, digitised figures and check values, each with a provenance sidecar).
