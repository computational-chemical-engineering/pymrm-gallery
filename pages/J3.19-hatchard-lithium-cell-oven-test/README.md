# J3.19: Hatchard et al. (2001): a lithium-ion cell in an oven, and what sets the temperature at which it runs away

The oven test of an 18650 lithium-ion cell (a cylinder of 18 mm by 65 mm), rebuilt from the paper: radial heat conduction, three exothermic reactions, convection and radiation at the surface. The page removes the reactions one at a time, compares the cell with a uniform cell of the same contents, and measures what each change does to the oven temperature at which the cell runs away.

- **Structures:** `S4` (transient conduction with immobile reactants), `S1` (the uniform cell)
- **Reference:** T. D. Hatchard, D. D. MacNeil, A. Basu and J. R. Dahn, J. Electrochem. Soc. 148(7), A755-A761 (2001), doi `10.1149/1.1377592`. Second document, for its cathode constants: G.-H. Kim, A. Pesaran and R. Spotnitz, J. Power Sources 170, 476-489 (2007), doi `10.1016/j.jpowsour.2007.04.018`.
- **Data:** highest points of the paper's own computed curves in Figs. 2 to 10, DIGITISED (tier 4), no measured curve digitised; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A lithium-ion cell in a hot oven either warms to a little above the oven temperature or, when its reactions release heat faster than its surface loses it, runs away to a much higher temperature. Hatchard and co-workers (2001) predict that a small cylindrical cell runs away from an oven temperature of about 150 <!-- claim: tc_uniform --> °C; this page recomputes that limit and what moves it. **The limit is set mainly by the cathode (the positive electrode) reacting with the electrolyte and by the heat loss at the surface: without the cathode reaction the model cell never runs away in the ovens tried, and `10 %` in the cathode rate or in the heat transfer coefficient moves the limit by 1.3 <!-- claim: cat10_min --> to 1.5 <!-- claim: cat10_max --> K.** Of the two other reactions, that of the lithium stored in the graphite counts (without it the limit is 2.4 <!-- claim: c14_li_min --> to 4.9 <!-- claim: c14_li_max --> K higher, but `10 %` of its heat moves it by less than 0.5 <!-- claim: li10_max --> K); the decomposition of the film on the graphite hardly does (less than 0.05 <!-- claim: c13_sei_max --> K: the printed amount is small and its heat comes early). The limit belongs to this model, which leaves out later reactions and venting, and is not a safe temperature for a real cell.

Without the cathode reaction the cell gets at most 11 <!-- claim: c15_overshoot_value --> K hotter than the oven. The radial profile of this cell moves the limit by only 0.1 <!-- claim: c9_min --> to 0.2 <!-- claim: c9_max --> K. The paper's uniform model "predicted a safe cell in an oven up to 3 K warmer than the full detail model" (p. A758); equal contents do not; cause not established.

- **Definitions.** Four criteria for runaway are used, the steepest rise of the peak for the main numbers. The limit runs from 148.2 <!-- claim: tc_low --> to 150.8 <!-- claim: tc_high --> °C; only a `20 K` overshoot reproduces the paper's outcomes.
- **3 K, candidates.** A can in 1 of 6 rings gives 2.8 <!-- claim: can6 --> K only with extra electrode material (Table I masses: -0.3 <!-- claim: can6_conserved --> K) and misses the drawn peaks (1.7 <!-- claim: c2_rms_can6 --> K against 0.36 <!-- claim: c2_rms_printed --> K); end faces in the uniform model only give 2.0 <!-- claim: ends_09 --> to 2.8 <!-- claim: ends_13 --> K.
- **SEI.** Small and early: `8.3` times the heat, as early, lowers the limit by 12.3 <!-- claim: c13_high --> K; the printed heat, up to `10000` times later, by 0.74 <!-- claim: c13_late --> K at the worst timing.
- **Lithium reaction.** Named by the authors as a cause beside the cathode (p. A759): in a `155 °C` oven the uniform cell gets 92.8 <!-- claim: li_peak_155 --> K above the oven with it, 45.6 <!-- claim: noli_peak_155 --> K without.
- **Drawn curves.** Figs. 2 to 4 need an oven at most 0.4 <!-- claim: c2_height_max --> K warmer, Figs. 6 to 10 up to 0.8 <!-- claim: c2_figs6to10_max --> K (reading error 0.4 <!-- claim: c2_figs6to10_err --> K). At `150 °C` the drawn model runs away, the measured cell does not.
- **Misprints and conflicts.** Eq. 2 (p. A755): wrong sign. Table I: "(min)" is 1/min. p. A758: Biot number "0.0179", the printed law gives 0.0277 <!-- claim: bi_150 -->. Table II holds Fig. 4's radii. p. A760: thin cell "overshoots by about 10°", Fig. 6 shows less.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the uniform cell, the resolved cell in pymrm, the collocation reference, the definitions of the critical oven temperature and the closed forms), `test_model.py`, `data/` (the digitised maxima and the check values, each with a provenance sidecar).
