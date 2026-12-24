# C2.21: Which printed rate law predicts a measured methanol tube fed with CO2 and hydrogen? (Slotboom et al., 2020)

Seven published rate laws of methanol synthesis are put, with their printed constants, in the isothermal tubes of Slotboom et al. (2020) and scored on 94 <!-- claim: n_runs --> measured runs with a feed of CO2 and hydrogen: the conversion of CO2, the share of the converted CO2 that becomes methanol, and the methanol yield. The page also shows the effect of the corrigendum to the Seidel law, the temperature window in which the laws differ, and how far a calibration on two runs carries. Runs on two other catalysts show where the order of the laws changes.

- **Structures:** `S2` (steady plug flow marched in the catalyst mass)
- **Reference:** Y. Slotboom et al., Chem. Eng. J. 389, 124181 (2020), doi `10.1016/j.cej.2020.124181`, with its Supporting Information. The laws: Seidel et al. (2018) with the corrigendum of 2020, Vanden Bussche and Froment (1996), Graaf et al. (1988), Nestler et al. (2020). The notebook also reads the energies of Mignard and Pritchard (2008) and uses Table A1 of Mbatha et al. (2023). The constants of Graaf et al. (1990) and Henkel (2011) are read from Nestler et al.; those two sources were not read.
- **Data:** Table E.10 of the Supporting Information and Table A1 of Mbatha et al. (printed, tier 2); vector, scan and eye readings of figures (tier 4) for checks and for Graaf's mixed reactor; critical constants from the NIST WebBook; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

You feed CO2 and hydrogen to a methanol reactor and must choose a published rate law. This page puts seven of them, with their printed constants, in the tubes of Slotboom and co-workers (2020): 94 <!-- claim: n_runs --> measured runs with one commercial catalyst, to which none of the seven was fitted. **At `220 °C` and below the laws disagree on where the CO2 goes: 28 % <!-- claim: k4_share_measured --> of the converted CO2 was measured as CO, the law of Vanden Bussche and Froment (1996) gives 62 % <!-- claim: k4_share_bussche --> and that of Seidel et al. (2018, with its corrigendum) 33 % <!-- claim: k4_share_seidel -->; from `240 °C` up these two do equally well on this share.** On this catalyst, take a law that Slotboom et al. fitted to these runs. On another catalyst the order can change, so measure CO and methanol in two runs of your own and fit one factor per reaction.

- **Ranges.** Seidel's data start at `230 °C`: all 35 <!-- claim: r3_seidel_cold_outside --> runs at `220 °C` and below extrapolate that law. The data of Nestler et al. (2020; 57 % <!-- claim: k4_share_nestler --> CO here) start at `220 °C` and `50 bar`: 23 <!-- claim: r3_nestler_cold_outside --> of these runs lie outside. The 1996 paper claims `180` to `280 °C`, `15` to `51 bar`, also without CO.
- **All runs.** Seidel's law misses the methanol share by 7 <!-- claim: k3_S_seidel --> points, the other six by 10 <!-- claim: o_six_min --> to 23 <!-- claim: o_six_max --> (rms). The two laboratories differ by up to 12 <!-- claim: r4_lab_gap --> points, so a few points at one condition do not rank two laws.
- **Methanol.** At `220 °C` and below the 1996 law gives 0.68 <!-- claim: k4_yield_ratio_bussche --> times the measured methanol, Seidel's law 1.16 <!-- claim: k4_yield_ratio_seidel --> times (medians).
- **Other catalysts.** In Graaf's mixed reactor his own two sets are closest (4 <!-- claim: r7_basket_graaf1988 --> and 5 <!-- claim: r7_basket_graaf1990 --> points); Seidel's law misses by 12 <!-- claim: r7_basket_seidel -->, the 1996 law by 48 <!-- claim: r7_basket_bussche -->. In CO-free runs of Mbatha et al. (2023, Table A1) at `210 °C` 51 % <!-- claim: r7_other_measured --> of the product is CO, nearer to the 1996 law (57 % <!-- claim: r7_other_bussche -->) than to Seidel's (33 % <!-- claim: r7_other_seidel -->); but those flows do not scale with the printed conversions.
- **Two runs of your own.** The lowest temperature and `240 °C` improved six laws in 81 <!-- claim: k5_scan_better_240 --> of 84 <!-- claim: k5_scan_fits --> cases; 3 <!-- claim: k5_scan_worse_240 --> did worse, so keep a third run as a test. Factors from the other laboratory helped less.
- **Copying constants.** Seidel: the corrigendum. 1996 law: its own Table 2, not reprints. Refitted Graaf law (Supporting Information, Table B.2): b = `14380 K` for the shift.
- **Known before.** Slotboom et al. rank Seidel's original constants first on `234` runs, `140` of them Seidel's own.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the laws with their constants, the tubes solved by pymrm and by LSODA, `predict` and `calibrate`), `test_model.py`, `data/` (the two tables, the figure readings, the critical constants and the check values, each with a provenance sidecar).
