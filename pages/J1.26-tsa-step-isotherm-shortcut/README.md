# J1.26: The TSA shortcut model with step isotherms: what an isothermal adsorption step leaves out

Joss et al. (2015) reduce a four-step temperature swing cycle to balances over the whole bed, with an adsorption step at constant temperature. Hefti et al. (2016) apply this shortcut to adsorbents whose CO2 isotherm has a step. The page rebuilds the shortcut with the printed isotherms, runs its adsorption step and then its whole cycle in a non-isothermal column with the gas flow as an unknown, and changes one assumption at a time.

- **Structures:** `S4`, `S5`, `S10` (convection with sharp fronts, adsorption coupled to heat, a flow and a pressure fixed by constraints)
- **Reference:** L. Joss, M. Gazzani, M. Hefti, D. Marx and M. Mazzotti, Ind. Eng. Chem. Res. 54, 3027-3038 (2015), doi `10.1021/ie5048829`: the shortcut. M. Hefti, L. Joss, Z. Bjelobrk and M. Mazzotti, Faraday Discuss. 192, 153-179 (2016), doi `10.1039/c6fd00040a`: the isotherms and all numbers. The resolved column, the envelope for composite fronts, the slice estimate and the margin study are the page's own.
- **Data:** Tables 1 to 5 of Hefti et al.; points of Figs. 6 to 8, DIGITISED, model results of the authors and used for comparison only; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**At the step time that just saturates an isothermal bed, a resolved column has reached 0.882 <!-- claim: f_Mn --> of the isothermal uptake with MOF-Mn (0.805 <!-- claim: read_min_Mn --> to 0.956 <!-- claim: read_max_Mn --> in the readings run) and 0.500 <!-- claim: f_Fe --> with MOF-Fe (0.476 <!-- claim: read_min_Fe --> to 0.592 <!-- claim: read_max_Fe -->). The loss is heat, not mass transfer: the printed uptake rate alone gives 0.996 <!-- claim: f_iso_Mn --> and 0.994 <!-- claim: f_iso_Fe -->. In the full cycle at the shortcut's step times the recovery with MOF-Mn falls from 0.902 <!-- claim: sc_Mn_r --> to 0.769 <!-- claim: cyc_Mn_r -->, and longer cooling brings it back to 0.899 <!-- claim: long_r --> at a productivity of 58.0 <!-- claim: long_Pr --> instead of 83.8 <!-- claim: sc_Mn_Pr --> kg/(m3 h).** Both papers name the direction of the effect and call the shortcut an upper bound; the page adds the size and the split.

- **Late, not lost.** The column reaches the isothermal uptake after 1.34 <!-- claim: t1_Mn --> (MOF-Mn) and 2.69 <!-- claim: t1_Fe --> (MOF-Fe) times the step time, with 0.327 <!-- claim: lost1_Mn --> and 0.817 <!-- claim: lost1_Fe --> of the CO2 fed lost.
- **Margin.** With adsorption at `305 K`, `80 %` of the isothermal uptake needs the step of MOF-Mn 45.4 <!-- claim: c9_margin --> K above the coolant (36.4 <!-- claim: margin_combo --> to 54.6 <!-- claim: margin_local --> K in the readings run). It moves with the heat transfer, the flow and the length of the column.
- **Close to the step the sign turns.** At `345 K` and `387 K` the column takes up 1.115 <!-- claim: c15_f345 --> times the isothermal uptake of MOF-Mn, because the coolant cools the bed below the adsorption temperature.
- **Against the printed numbers.** The four optima fall on the printed nodes or one node away. The largest productivities are 85.3 <!-- claim: c3_Pr_Mn --> against the printed `91` and 70.1 <!-- claim: c3_Pr_Fe --> against `72`, and the smallest heat demand of MOF-Mn is 2.46 <!-- claim: c3_e_Mn --> against `2.4 MJ/kg`. The cause is open and nothing was tuned.
- **Misprints and gaps in the papers.**
  - Hefti p. 160 names "(T_ads and T_cool)" where the second is the desorption temperature; Table 4 gives chi_2 in 1/K, while Eq. 7 needs K; p. 169 calls the productivity of MOF-Mn "20% higher" where the labels of Fig. 7 are `91` and `72`.
  - Joss Table 1 prints the heating temperature in the energy balance of the cooling step; Eq. 14 has the cooling temperature.
  - Not printed: bed pressure, gas heat capacity, the void fraction used, and the step times of any detailed run.
  - The printed mean heat of MOF-Mn, `58.1 kJ/mol`, is smaller than the isosteric heat of the same isotherm at the step. With the local heat the uptake fraction is 0.805 <!-- claim: var_local_Mn -->.
- **Limits.** One uptake rate, one column and one coolant temperature. The confidence intervals of the isotherm constants are not propagated. No measurement is used.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the isotherm, the shortcut, the column and cycle solved by `pymrm.newton`, the slice estimate, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
