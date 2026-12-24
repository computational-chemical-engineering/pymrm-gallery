# C2.28: Noureddini and Zhu (1997): soybean-oil transesterification, and the sign of two activation energies

Biodiesel is made from vegetable oil and methanol in three reversible steps; Noureddini and Zhu (1997) give rate constants at `50 °C` and activation energies for all six reactions. The page combines the two tables and asks what the sign of the last two energies does to a calculated batch.

- **Structures:** `S1` (batch in time)
- **Reference:** H. Noureddini and D. Zhu, J. Am. Oil Chem. Soc. 74(11), 1457-1463 (1997), doi `10.1007/s11746-997-0254-2` (journal page = PDF page + 1456).
- **Data:** PRINTED: Tables 1 and 2 and the factors on p. 1462. DIGITISED: Figs. 3 to 7. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Table 1 prints the two energies of the last step, monoglyceride to glycerol and back, without a minus sign, but p. 1462 and Figs. 6 and 7 show both constants falling as the temperature rises, which in `k = A exp(-E/RT)` needs one. **With the `50 °C` constants of Table 2 and `6 mol` methanol per mol oil, the calculated time to `70 %` ester yield at `70 °C` is 3.8 <!-- claim: r3_t70_70_printed --> min with the energies as printed and 7.8 <!-- claim: r3_t70_70_minus --> min with a minus sign on those two.** The factor depends on the target (1.5 <!-- claim: r3_ratio_target50 --> at `50 %` yield, 2.2 <!-- claim: r3_ratio_target80 --> at `80 %`), and at `30 °C` the times to `70 %` are close and in the reverse order (65 <!-- claim: r3_t70_30_printed --> against 58 <!-- claim: r3_t70_30_minus --> min). Check the sign against p. 1462 and use the constants near `50 °C`.

- **Other constants.** With the other sets of constants tried the factor runs from 1.46 <!-- claim: r3_alt_ratio_min --> to 2.23 <!-- claim: r3_alt_ratio_max -->.
- **The paper reads the numbers both ways:** as positive on p. 1460 and p. 1461, as falling constants on p. 1462. Why the table has no sign is not established; it may list sizes.
- **Second column of Table 1.** The difference between the two columns misses the range that a linear fit of `ln k` allows for any rate data in 12 <!-- claim: r1_outside_band --> of 12 cells. Do not use the `n = 1` columns.
- **Eq. 3** has two misprints in the terms used here: `k2[DG][A]` for `k2[DG][E]` in d[TG]/dt, and a double minus in d[A]/dt.
- **Table 2 does not redraw Fig. 5:** RMS 0.053 <!-- claim: r4_rms_table2 --> mol/L. Cause not established.
- **Limits.** Calculated times, not measured ones; the slow first minutes are left out. The conversions alone do not settle the sign (planning refits, not repeated here). With the constants read from Figs. 6 and 7 at `70 °C` the time is 6.7 <!-- claim: r3_own_t70_fig7 --> min, but the equilibrium yield is nearer to that of the printed signs.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the equilibrium root, `time_to_yield` for reuse, and the studies as functions of one configuration), `test_model.py`, `data/`.
