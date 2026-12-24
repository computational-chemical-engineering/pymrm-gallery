# C2.28: Noureddini and Zhu (1997): soybean-oil transesterification, and the sign of two activation energies

A batch model of biodiesel from soybean oil and methanol with the rate constants and activation energies printed by Noureddini and Zhu (1997): what the sign of two of the energies does to the calculated times.

- **Structures:** `S1` (batch in time)
- **Reference:** H. Noureddini and D. Zhu, J. Am. Oil Chem. Soc. 74(11), 1457-1463 (1997), doi `10.1007/s11746-997-0254-2` (journal page = PDF page + 1456).
- **Data:** PRINTED: Tables 1 and 2 and the factors on p. 1462. DIGITISED: Figs. 3 to 7 and three markers of Fig. 2. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Biodiesel is made from vegetable oil and methanol in three reversible steps. Noureddini and Zhu (1997) give rate constants at `50 °C` (Table 2) and activation energies to carry them to other temperatures (Table 1). Table 1 prints the two energies of the last step, monoglyceride to glycerol and back, without a minus sign, so both constants would rise with temperature, while the text on p. 1462 and Figs. 6 and 7 report that they fall. **At `70 °C` the time to `70 %` ester yield calculated from the two tables is 3.8 <!-- claim: r3_t70_70_printed --> min with the energies as printed and 7.8 <!-- claim: r3_t70_70_minus --> min with a minus sign on those two.** To follow the paper's text, put the minus sign on both energies, and treat the times as estimates: Fig. 4 shows about 7.1 <!-- claim: r3_fig4_t70_70 --> min at `70 °C`, and at `50 °C`, where the sign plays no part, about 22 <!-- claim: r3_fig4_t70_50 --> min where Table 2 gives 15 <!-- claim: r2_t70_50_lag -->, slow start included.

- **The error changes direction with temperature.** With the minus signs the calculated time is too short at `40` and `50 °C` and too long at `70 °C`. At `30 °C` it is 58 <!-- claim: r3_t70_30_minus --> min (65 <!-- claim: r3_t70_30_printed --> as printed), but the run of Fig. 4 stands at `65 %` after `90 min`.
- **Constants without energies.** Fig. 7 plots the constants at `30` to `70 °C`; those for `70 °C` give 6.7 <!-- claim: r3_own_t70_fig7 --> min.
- **Other constants.** The two times differ by a factor of 2.0 <!-- claim: r3_ratio_70 --> with the two tables. Eleven other combinations, taken from the paper or fitted to its Fig. 5, give 1.46 <!-- claim: r3_alt_ratio_min --> to 1.85 <!-- claim: r3_alt_ratio_next -->. A change of `k3` or of the methanol ratio that makes Table 2 nearly redraw Fig. 5 gives up to 2.23 <!-- claim: r3_alt_ratio_max -->.
- **Column of Table 1.** Take the columns headed Arrhenius (`n = 0`). Apart from the sign they match the slopes of Figs. 6 and 7 within `2 %` in 11 <!-- claim: r1_slopes_match_n0 --> of 12 cells. The exception is the forward energy of the last step used here: `6421` cal/mol in the table, `4667` from Fig. 7, which lowers the factor to `1.65`.
- **Not settled.** Table 2 reaches `70 %` yield at 14.8 <!-- claim: r4_t70_table2 --> min where the curve drawn in Fig. 5 has it at about 20 <!-- claim: r4_t70_drawn -->; the cause is not established. The measured conversions do not decide the sign: with Table 2 the printed signs fit Fig. 4 slightly better at 3 <!-- claim: r3_fig4_printed_better --> of 4 temperatures.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the equilibrium root, `time_to_yield` for reuse, and the studies as functions of one configuration), `test_model.py`, `data/`.
