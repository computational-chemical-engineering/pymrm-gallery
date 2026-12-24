# J3.19: Hatchard et al. (2001): a lithium-ion cell in an oven, and what sets the temperature at which it runs away

The oven test of an 18650 lithium-ion cell (a cylinder of 18 mm by 65 mm), rebuilt from the paper: radial heat conduction, three exothermic reactions, convection and radiation at the surface. The page removes the reactions one at a time, compares the cell with a uniform cell of the same contents, and measures what each change does to the oven temperature at which the cell runs away.

- **Structures:** `S4` (transient conduction with immobile reactants), `S1` (the uniform cell)
- **Reference:** T. D. Hatchard, D. D. MacNeil, A. Basu and J. R. Dahn, J. Electrochem. Soc. 148(7), A755-A761 (2001), doi `10.1149/1.1377592`. Second document, for its cathode constants: G.-H. Kim, A. Pesaran and R. Spotnitz, J. Power Sources 170, 476-489 (2007), doi `10.1016/j.jpowsour.2007.04.018`.
- **Data:** highest points of the paper's own computed curves in Figs. 2 to 10, DIGITISED (tier 4), no measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A lithium-ion cell in a hot oven either warms up a little more than the oven or runs away, and the oven temperature that separates the two is what an oven test looks for. **In the model of Hatchard and co-workers (2001) for a cell of `18 mm` diameter that temperature is about 150 <!-- claim: tc_uniform --> °C, and the cathode reaction and the heat loss set it: without the cathode reaction the cell never gets more than `11 K` hotter than an oven of `120 to 300 °C`, and `10 %` in the heat transfer coefficient moves the limit by 1.3 <!-- claim: c17_h_min --> to 1.5 <!-- claim: c17_h_max --> K.** The heat of the SEI (the film on the anode, which decomposes first) moves it by less than 0.05 <!-- claim: c13_sei_max --> K, because it is released long before the peak. The radial temperature profile moves it by 0.1 <!-- claim: c9_min --> to 0.2 <!-- claim: c9_max --> K (Biot number 0.03 <!-- claim: bi_150 -->), so one uniform temperature is good enough for this cell. Both this paper and Kim and co-workers (2007) describe this order of events in words; the page adds the sizes.

This is a model of an oven test. It gives no safe operating temperature for a real cell.

- **"About".** Neither paper prints a criterion for runaway. Over four definitions, for the uniform and the resolved cell, the critical oven temperature runs from 148.2 <!-- claim: tc_low --> to 150.8 <!-- claim: tc_high --> °C. Half a unit in the last printed digit of the cathode activation energy moves it by 1.8 <!-- claim: tc_E_rounding --> K.
- **The paper's 3 K.** The authors report that their uniform temperature model "predicted a safe cell in an oven up to 3 K warmer than the full detail model" (p. A758). Their full detail model also has a can in its outer ring, and the paper does not say what the uniform model contains, so that number need not measure the profile alone and does not contradict the small shift found here. Two candidates are computed, a can in the outer of six rings (2.8 <!-- claim: can6 --> K) and heat exchange through the end faces in the uniform model only (2.0 <!-- claim: ends_09 --> to 2.8 <!-- claim: ends_13 --> K). Cause not established.
- **SEI.** Its heat hardly counts because it comes early: with a reaction `100` times slower the same heat lowers the critical temperature by 0.74 <!-- claim: c13_late --> K. With the paper's high-area carbon, which has `8.3` times the SEI heat, it is 12.3 <!-- claim: c13_high --> K lower.
- **Intercalated lithium** (the lithium stored in the graphite). Without its reaction the critical temperature is 2.4 <!-- claim: c14_li_min --> to 4.9 <!-- claim: c14_li_max --> K higher, depending on the definition.
- **Constants of Kim et al.** Their Table 1 credits a cathode frequency factor to Hatchard et al. that is `100` times the printed one, with a higher activation energy. In Hatchard's cell this pair raises the critical temperature by 0.7 <!-- claim: c16_kim_min --> to 1.6 <!-- claim: c16_kim_max --> K.
- **Drawn curves.** The resolved cell meets the heights of the eight curves of Figs. 2 to 4 with an oven at most 0.4 <!-- claim: c2_height_max --> K warmer; Figs. 6 to 10 need up to 0.80 <!-- claim: c2_figs6to10_max --> K. The four curves of Fig. 5 need 1.4 <!-- claim: c3_mean --> K on average: they behave like an oven warmer than their label of `140 °C`. A can in the outer of `40` rings fits Figs. 2 to 4 slightly better than the printed contents alone (0.24 <!-- claim: c2_rms_can40 --> against 0.36 <!-- claim: c2_rms_printed --> K), so the curves select neither.
- **Misprints and conflicts in the paper.**
  - Eq. 2 (p. A755): the first term has the wrong sign; Eq. 1 for the neighbouring ring carries the same flux with the same sign.
  - Table I (p. A757): the frequency factors carry the unit "(min)"; read as 1/min they redraw Fig. 9.
  - p. A758: the Biot number of the battery is printed as "0.0179"; the printed heat transfer law gives 0.0277 <!-- claim: bi_150 -->. Cause not established.
  - Table II (p. A759) is headed "for Fig. 5" and holds the radii of Fig. 4.
  - Kim et al., Table 1 (p. 477): "13508E5" and "1396E5" J/mol lack the decimal point.
- **Limits.** The reactions act on each other through the temperature only, so the model cannot show what a lost SEI does to the graphite. The later cathode reactions and the electrolyte decomposition are left out, as the paper says.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the uniform cell, the resolved cell in pymrm, the collocation reference, the definitions of the critical oven temperature and the closed forms), `test_model.py`, `data/` (the digitised maxima and the check values, each with a provenance sidecar).
