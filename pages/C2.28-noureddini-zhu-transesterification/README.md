# C2.28: Noureddini and Zhu (1997): soybean-oil transesterification, and the sign of two activation energies

A batch model of biodiesel from soybean oil and methanol with the rate constants and activation energies printed by Noureddini and Zhu (1997): what the sign of two of the energies does to the calculated times.

- **Structures:** `S1` (batch in time)
- **Reference:** H. Noureddini and D. Zhu, J. Am. Oil Chem. Soc. 74(11), 1457-1463 (1997), doi `10.1007/s11746-997-0254-2` (journal page = PDF page + 1456).
- **Data:** PRINTED: Tables 1 and 2 and the factors on p. 1462. DIGITISED: Figs. 3 to 7 and three markers of Fig. 2. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Biodiesel is made from vegetable oil and methanol in three reversible steps; Noureddini and Zhu (1997) give rate constants at `50 °C` (Table 2) and activation energies to carry them to other temperatures (Table 1). Table 1 prints the two energies of the last step, monoglyceride to glycerol and back, without a minus sign, so both constants would rise with temperature, while the text on p. 1462 and Figs. 6 and 7 report that they fall. **At `70 °C` the time to `70 %` ester yield calculated from the two tables is 3.8 <!-- claim: r3_t70_70_printed --> min with the energies as printed and 7.8 <!-- claim: r3_t70_70_minus --> min with a minus sign on those two.** With the other sets of constants tried, the factor of 2 <!-- claim: r3_ratio_70 --> between the two times becomes 1.5 <!-- claim: r3_alt_ratio_min --> to 2.2 <!-- claim: r3_alt_ratio_max -->. To follow the paper's text, put the minus sign on both energies. Treat the result as an estimate, also at `50 °C`, where the sign plays no part: Table 2 gives about 15 <!-- claim: r2_t70_50_lag --> min there, slow start included, and the paper's Fig. 4 shows about 22 <!-- claim: r3_fig4_t70_50 -->.

- **Other constants.** 2.0 <!-- claim: r3_ratio_70 --> is the largest factor of twelve sets of constants tried; the others give 1.46 <!-- claim: r3_alt_ratio_min --> to 1.85 <!-- claim: r3_alt_ratio_next -->. Two single changes that nearly redraw Fig. 5 give up to 2.23 <!-- claim: r3_alt_ratio_max -->.
- **At `30 °C`** the times to `70 %` are close and in the reverse order (65 <!-- claim: r3_t70_30_printed --> against 58 <!-- claim: r3_t70_30_minus --> min); the order changes at a target yield of 73 <!-- claim: r3_order_change_30 --> %. At `70 °C` the factor is 1.5 <!-- claim: r3_ratio_target50 --> at `50 %` yield and 2.2 <!-- claim: r3_ratio_target80 --> at `80 %`.
- **Second column of Table 1.** Take the `n = 0` columns: they match the slopes of Figs. 6 and 7 within `2 %` in 11 <!-- claim: r1_slopes_match_n0 --> of 12 cells. The difference between the columns misses what linear fits of `ln k` allow in 12 <!-- claim: r1_outside_band --> of 12. For the time it matters little (R1).
- **Table 2 does not redraw Fig. 5:** RMS 0.053 <!-- claim: r4_rms_table2 --> mol/L, and `70 %` yield at 14.8 <!-- claim: r4_t70_table2 --> min where the drawn curve has it at about 20 <!-- claim: r4_t70_drawn -->. The table lists averages; whether that is the cause is not established.
- **Limits.** Calculated times, too short already at `50 °C`: 15 <!-- claim: r2_t70_50_lag --> min with the slow start (13.3 <!-- claim: r2_t70_50 --> without) against about 22 <!-- claim: r3_fig4_t70_50 --> in Fig. 4. At `70 °C` Fig. 4 gives 7.1 <!-- claim: r3_fig4_t70_70 --> min and the constants of Fig. 7 give 6.7 <!-- claim: r3_own_t70_fig7 --> min, but with an equilibrium yield nearer to that of the printed signs. The conversions do not settle the sign: with Table 2 the printed signs fit Fig. 4 slightly better at 3 <!-- claim: r3_fig4_printed_better --> of 4 temperatures, the minus signs at `70 °C`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the equilibrium root, `time_to_yield` for reuse, and the studies as functions of one configuration), `test_model.py`, `data/`.
