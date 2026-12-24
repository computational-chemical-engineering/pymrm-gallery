# J3.19: Hatchard et al. (2001): a lithium-ion cell in an oven, and what sets the temperature at which it runs away

The oven test of an 18650 lithium-ion cell (a cylinder of 18 mm by 65 mm), rebuilt from the paper: radial heat conduction, three exothermic reactions, convection and radiation at the surface. The page removes the reactions one at a time, compares the cell with a uniform cell of the same contents, and measures what each change does to the oven temperature at which the cell runs away.

- **Structures:** `S4` (transient conduction with immobile reactants), `S1` (the uniform cell)
- **Reference:** T. D. Hatchard, D. D. MacNeil, A. Basu and J. R. Dahn, J. Electrochem. Soc. 148(7), A755-A761 (2001), doi `10.1149/1.1377592`. Second document, for its cathode constants: G.-H. Kim, A. Pesaran and R. Spotnitz, J. Power Sources 170, 476-489 (2007), doi `10.1016/j.jpowsour.2007.04.018`.
- **Data:** highest points of the paper's own computed curves in Figs. 2 to 10, DIGITISED (tier 4); one measured curve read by eye; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A lithium-ion cell in a hot oven either warms to a little above the oven temperature or, when its reactions release heat faster than its surface loses it, runs away to a much higher temperature. Hatchard and co-workers (2001) predict that a small cylindrical cell runs away from an oven temperature of about 150 <!-- claim: tc_uniform --> °C, set off by the accelerating reaction of its cathode (the positive electrode) with the electrolyte; this page recomputes that limit and measures what moves it. **The limit is set mainly by the cathode reaction and by the heat loss at the surface: without the cathode reaction the model cell never runs away in ovens of `120` to `300 °C`, and `10 %` in the cathode rate or in the heat transfer coefficient moves the limit by 1.3 <!-- claim: cat10_min --> to 1.5 <!-- claim: cat10_max --> K.** Of the two other reactions, that of the lithium stored in the graphite counts (removing it raises the limit by 2.4 <!-- claim: c14_li_min --> to 4.9 <!-- claim: c14_li_max --> K, `10 %` of its heat moves it by less than 0.5 <!-- claim: li10_max --> K); the decomposition of the film on the graphite hardly does (removing it moves the limit by less than 0.05 <!-- claim: c13_sei_max --> K: the printed amount is small and its heat comes early). The limit belongs to this model, which leaves out later reactions and venting, and is no safe temperature for a real cell.

- **Definition of the limit.** The paper prints no criterion for runaway. The page takes the oven temperature at which the peak temperature rises fastest; with a peak `20`, `30` or `50 K` above the oven the limit runs from 148.2 <!-- claim: tc_low --> to 150.8 <!-- claim: tc_high --> °C. Only `20 K` agrees with all `12` outcomes read from the paper (high-area carbon apart); the page's own choice misses `3`, by at most `1.5 K`.
- **Measured cell.** In the `150 °C` oven the paper's model cell runs away; the measured cell, which has a cooling safety vent, had not when its drawn record stops after about `100 min`.
- **Uniform temperature.** One temperature for the whole cell puts the limit only 0.1 <!-- claim: c9_min --> to 0.2 <!-- claim: c9_max --> K higher than a radial profile does. The paper reports up to 3 K between its two models (p. A758); with equal contents we do not find that, cause not established.
- **More film.** With `8.3` times the film heat (the paper's high-area carbon) the limit is 12.3 <!-- claim: c13_high --> K lower (steepest rise).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the uniform cell, the resolved cell in pymrm, the collocation reference, the definitions of the critical oven temperature and the closed forms), `test_model.py`, `data/` (the digitised maxima and the check values, each with a provenance sidecar).
