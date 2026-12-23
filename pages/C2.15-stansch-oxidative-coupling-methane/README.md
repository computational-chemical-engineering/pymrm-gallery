# C2.15: Stansch, Mleczko and Baerns (1997): what limits the C2 yield in oxidative coupling of methane, and which printed rates to use

Stansch, Mleczko and Baerns (1997) fitted ten rate equations to 135 runs of oxidative coupling of methane over La2O3/CaO. The page puts them in an isothermal nine-species plug flow, asks which loss caps the yield of ethane plus ethylene (C2) at which temperature, and checks whether the paper's Table 3, its quoted rate ratios and its measured runs agree with each other.

- **Structures:** `S2` (plug flow)
- **Reference:** Z. Stansch, L. Mleczko and M. Baerns, Ind. Eng. Chem. Res. 36(7), 2568-2579 (1997), doi `10.1021/ie960562k` (journal page = PDF page + 2567).
- **Data:** Figs. 2, 3, 4, 5 (700 °C), 6, 7 and the upper points of 9c, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the rate set of Table 3 two groups of reactions hold down the C2 yield, and they change place near 814 <!-- claim: T_cross --> °C (`70 %` CH4, `10 %` O2, isothermal, `101.325` kPa). Halving the direct oxidation of methane raises the C2 yield at oxygen exhaustion by 4.3 <!-- claim: gain_a_750 --> points at 750 °C and 0.46 <!-- claim: gain_a_900 --> at 900 °C; halving the oxidation of ethane and ethylene raises it by 0.29 <!-- claim: gain_b_750 --> and 3.9 <!-- claim: gain_b_900 --> points. The switch rests on the table's rate of ethylene oxidation, which the runs at 830 °C do not pin down: 0.19 <!-- claim: fit6_factor --> times that rate fits them better on average, and so does no ethylene oxidation at all, and then the direct oxidation of methane is the larger loss from 700 to 955 °C.**

- A halved rate is a sensitivity of the rate set, not an existing catalyst. Over the alternatives tried, a list and not a bound, the crossing lies between 766 <!-- claim: T_low --> and 867 <!-- claim: T_high --> °C; with ethylene oxidation switched off there is none. The paper says in words that the higher reactivity of the C2+ products limits the yield in fixed beds (p. 2568, from the literature) and that the ethane yield "is strongly influenced by consecutive reactions, especially at high temperatures" (p. 2570).
- **Table 3 against the runs of Fig. 2.** At 830 °C the mean relative error is 0.076 <!-- claim: c11_ethane_value --> for ethane. Recorded misses: ethylene plus higher hydrocarbons at 830 °C is off by 0.41 <!-- claim: c12_ethylene_value --> (too low); at 700 °C ethane is off by 0.25 <!-- claim: c11b_ethane --> and methane conversion by 0.23 <!-- claim: c11b_methane -->. The constants were fitted to these runs.
- **Conflicts inside the paper.**
  - Ratios of p. 2576: Table 3 gives r5/r2 = 0.49 <!-- claim: r5_r2 -->, r6/r2 = 0.16 <!-- claim: r6_r2 --> and r6/r8 = 2616 <!-- claim: r6_r8 -->, printed `5`, `42` and `230`. Rounding leaves a factor 5.1 <!-- claim: c1_miss_value --> or more (orders printed as `0` and `1.0` taken as exact). For the first two the measured runs side with the table. Two slips that would give the printed values are shown as a reconstruction only.
  - Eq. 12 (p. 2573) prints the enthalpy and pressure of O2 in its CO2 term; the page uses those of CO2, as the text implies.
  - The text exchanges the activation energies of steps 1 and 3 (p. 2576) and prints `-182` for the `-186` kJ/mol of Table 3 (p. 2577).
- **Not printed, so CHOSEN or scored:** the exponent of Eq. 13, the total pressure, the temperature profiles, the gas volume and the carbon basis of Fig. 4.
- **Limits.** Not for other catalysts, conditions outside Table 2, or beds with much gas volume. Planned gallery cases on oxidative coupling: D2.9 and B1.16.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rates, the pymrm plug flow, the march in the oxygen flow, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (seven digitised figures and the check values, each with a provenance sidecar).
