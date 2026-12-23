# C2.15: Stansch, Mleczko and Baerns (1997): what limits the C2 yield in oxidative coupling of methane, and which printed rates to use

Stansch, Mleczko and Baerns (1997) fitted ten rate equations to 135 runs of oxidative coupling of methane over La2O3/CaO. The page puts them in an isothermal nine-species plug flow, asks which loss caps the yield of ethane plus ethylene (C2) at which temperature, and checks whether the paper's Table 3, its quoted rate ratios and its measured runs agree with each other.

- **Structures:** `S2` (plug flow)
- **Reference:** Z. Stansch, L. Mleczko and M. Baerns, Ind. Eng. Chem. Res. 36(7), 2568-2579 (1997), doi `10.1021/ie960562k` (journal page = PDF page + 2567).
- **Data:** Figs. 2, 3, 4, 5 (700 °C), 6, 7 and the upper points of 9c, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the rate equations of Stansch, Mleczko and Baerns (1997) for coupling methane to ethane and ethylene, the main loss of C2 yield changes near 814 <!-- claim: T_cross --> °C: direct oxidation of methane below it, oxidation of the products above it.** Halving the first raises the yield by 4.3 <!-- claim: gain_a_750 --> points at 750 °C and 0.5 <!-- claim: gain_a_900 --> at 900 °C; halving the second by 0.3 <!-- claim: gain_b_750 --> and 3.9 <!-- claim: gain_b_900 -->. The change rests on the oxidation rate of ethylene, which the runs at 830 °C do not fix. At a fifth of that rate a refit does about as well and the change moves to 840 <!-- claim: refit_T_slow --> °C; without it methane oxidation dominates up to 955 °C. Calculated for `70 %` CH4, `10 %` O2, isothermal, 1 atm, to oxygen exhaustion.

- A halved rate is a sensitivity of the rate set, not an existing catalyst. Over the alternatives tried, a list and not a bound, the crossing lies between 766 <!-- claim: T_low --> and 866 <!-- claim: T_high --> °C; with ethylene oxidation switched off there is none. The second loss is the oxidation of CO, not that of the products, up to 761 <!-- claim: T_co --> °C. The paper says in words that the higher reactivity of the C2+ products limits the yield in fixed beds (p. 2568, from the literature) and that the ethane yield "is strongly influenced by consecutive reactions, especially at high temperatures" (p. 2570).
- **Rate of ethylene oxidation.** With the other nine rates as printed, 0.19 <!-- claim: fit6_factor --> times the printed rate fits the six runs at 830 °C better, and so does none. With steps 1 to 5 refitted by one factor each, the mean error is 0.093 <!-- claim: refit_printed --> with the printed rate, 0.098 <!-- claim: refit_slow --> with about 0.19 <!-- claim: fit6_factor --> times that rate and 0.105 <!-- claim: refit_off --> with none; the crossing is then at 767 <!-- claim: refit_T_printed --> °C, at 840 <!-- claim: refit_T_slow --> °C, or absent. The authors also studied ethane and ethylene "under OCM conditions" (p. 2572); Figs. 2 to 7 show no such run with oxygen.
- **Order of oxygen in step 2.** Fitted per temperature it is `0.65` at 750 °C and `1.0` at 700 °C, not the `0.40` of Table 3 (p. 2576). With `0.65` and the other constants kept, the gains at 750 °C are 2.7 <!-- claim: order_gain_a --> and 0.09 <!-- claim: order_gain_b --> points.
- **Table 3 against the runs of Fig. 2.** At 830 °C the mean relative error is 0.076 <!-- claim: c11_ethane_value --> for ethane. Recorded misses: ethylene plus higher hydrocarbons at 830 °C is off by 0.41 <!-- claim: c12_ethylene_value --> (too low), CO and CO2 by 0.21 <!-- claim: co_830 --> and 0.20 <!-- claim: co2_830 --> (paper: `14 %` for CO2 and, in integral runs, for CO); at 700 °C ethane is off by 0.25 <!-- claim: c11b_ethane --> and methane conversion by 0.23 <!-- claim: c11b_methane -->: the calculated oxygen conversion there is 0.81 <!-- claim: xo2_700_1 --> times the measured one at the shortest contact time and 1.48 <!-- claim: xo2_700_6 --> times at the longest. The constants were fitted to these runs.
- **Conflicts inside the paper.**
  - Ratios of p. 2576: Table 3 gives r5/r2 = 0.49 <!-- claim: r5_r2 -->, r6/r2 = 0.16 <!-- claim: r6_r2 --> and r6/r8 = 2616 <!-- claim: r6_r8 -->, printed `5`, `42` and `230`. Rounding leaves a factor 5.1 <!-- claim: c1_miss_value --> or more (orders printed as `0` and `1.0` taken as exact). For the first two the measured runs side with the table. Two slips that would give the printed values are shown as a reconstruction only.
  - Eq. 12 (p. 2573) prints the enthalpy and pressure of O2 in its CO2 term; the page uses those of CO2, as the text implies.
  - The text exchanges the activation energies of steps 1 and 3 (p. 2576) and prints `-182` for the `-186` kJ/mol of Table 3 (p. 2577).
  - At 700 °C and nearly the same pressures, the C2 rate from the first point of Fig. 2 is 3.9 <!-- claim: fig2_over_fig6 --> times that of Fig. 6. The cause is not established.
- **Not printed, so CHOSEN or scored:** the exponent of Eq. 13, the total pressure, the temperature profiles, the gas volume and the carbon basis of Fig. 4.
- **Limits.** Not for conditions outside Table 2 or beds with much gas volume. The authors propose the kinetics for similar catalysts too, after adjusting the parameters (pp. 2573 and 2577); that is not tested here. Planned gallery cases on oxidative coupling: D2.9 and B1.16.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rates, the pymrm plug flow, the march in the oxygen flow, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (seven digitised figures and the check values, each with a provenance sidecar).

## Corrections

- 2026-12-23: said that per unit of partial pressure Table 3 gives `16.3` and `16.4` for ethane and ethylene against methane. Those numbers compare with the extent of the coupling step alone. Against the whole conversion of methane (steps 1, 2 and 3, two CH4 per extent of step 2) they are 5.3 <!-- claim: conv_c2h6 --> and 5.4 <!-- claim: conv_c2h4 -->.
- 2026-12-23: said that "The rate set is too fast at 700 °C". In the runs of Fig. 2 it is too slow at short and too fast at long contact time: the calculated oxygen conversion is 0.81 <!-- claim: xo2_700_1 --> to 1.48 <!-- claim: xo2_700_6 --> times the measured one. It is too fast against the C2 rates of Figs. 5 and 6.
- 2026-12-23: said that `0.19` times the printed rate of ethylene oxidation, or none, fits the runs at 830 °C better, without the condition that the other nine rates stay as printed. With steps 1 to 5 refitted the printed rate does as well, so the runs do not favour a slower one. The text could also be read as if methane oxidation were the larger loss up to 955 °C at `0.19` times the rate; that holds only without ethylene oxidation.
- 2026-12-23: said that two groups of reactions hold down the C2 yield. The oxidation of CO is a third, and it costs more yield than that of ethane and ethylene up to 761 <!-- claim: T_co --> °C.
- 2026-12-23: listed the misses of Table 3 at 830 °C without CO and CO2, which are off by 0.21 <!-- claim: co_830 --> and 0.20 <!-- claim: co2_830 -->.
