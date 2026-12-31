# D3.12: Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells

A bed of pine bark is lit on top and fed with air from below; the flame travels down, against the air. The page solves a one-dimensional front model with the front speed as an unknown and asks what the measured speed and the measured bed temperature behind the flame tell about the heat that the tube wall takes.

- **Structures:** `S5`, `S7`, `S10`, `S4`
- **Reference:** F. V. Tinaut, A. Melgar, J. F. Pérez, A. Horrillo, Fuel Processing Technology 89, 1076-1089 (2008), doi `10.1016/j.fuproc.2008.04.010` (journal page = PDF page + 1075). Works that the paper cites were not consulted. Mahapatra, Kumar and Dasappa (2016), Fuel Process. Technol. 145, 76-89, is a later paper on fronts in packed beds; it was not read for this page. Di Blasi and Branca (2013), Fuel 104, 847-860, was read on p. 858 only, for the sentence credited in the notebook.
- **Data:** Figs. 4 to 8 (measured points, digitised, tier 4) and Fig. 5 also 100 mm behind the front, and one height of the computed curves of Fig. 10; rows of a second program for checking; the page's own repeated fits (`make_scan.py`: `scan.csv`, `no_loss.csv`, `with_loss.csv`). Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The speed of a flame in a narrow bed of bark does not by itself tell how much heat the tube wall takes. The temperature of the bed behind the flame together with its fall points to a loss, but not to its size.** Tinaut et al. (2008) lit such a bed on top and let the flame travel down against the air; in one of their runs (C5) it moved at `13.5 mm/min`, and `145 mm` behind it thermocouples near the wall read about `900 K` and were falling. A one-dimensional model of the front meets that speed without any heat to the wall, but then, with this page's base inputs, the bed stays at 1142 <!-- claim: T145_none --> K and hardly cools. With heat loss the model can meet the speed, the temperature and the cooling together, but not with one loss only: in the fits found, the wall has taken 10 % <!-- claim: wl_C5_share_low --> to 20 % <!-- claim: wl_C5_share_wall_high --> of the heat by `60 mm` behind the front with a wall at room temperature, and in some fits with a tube that stores heat more than half <!-- claim: wl_C5_share_high -->; an upper limit was not found, and the inputs behind this spread are not printed in the paper.

- **What speaks against a loss.** With the base inputs, the fit without loss predicts the other eight measured speeds better as a set than the fit with loss (rms of ln speed ratio 0.100 <!-- claim: rms_lnV_none --> against 0.303 <!-- claim: rms_lnV_both -->).
- **The test.** A front fitted to the measured speed should also give the bed temperature at `145 mm` and its fall from `100 mm` to `145 mm`. Without loss no front <!-- claim: nl_both_count --> did, at any of the eight conditions with temperatures. The fronts with loss are fitted to that temperature as well, so for them only the fall is a test: they met it at seven <!-- claim: wl_conditions_met -->, at C2 (`4 mm` particles) only one front did; for other readings of the fall the count is six <!-- claim: wl_met_low --> or seven.
- **Where it fails.** At C4 (`15 mm` particles, most air) neither kind meets it: the bed fell by about 90 <!-- claim: fall_high --> K, the largest fall with loss is 30 <!-- claim: wl_C4_largest_fall --> K.
- **Its limits.** It holds for the input sets tried, with a heat transfer between gas and particles of at least about `0.02` times the printed correlation, the low end of the paper's range.
- **The paper** attributes the cooling in its own model mainly to the wall (p. 1085), and for the particles also to the reduction reactions (p. 1086). In its computed C5 profile 0.39 <!-- claim: paper_left_share --> of the heat released is in neither gas nor bed `30 mm` behind the flame, unburnt CO and H2 counted; its Fig. 12, the heat from the gas alone to the wall, can be read as 0.01 <!-- claim: fig12_share_low --> or 0.38 <!-- claim: fig12_share_high --> of the heat released.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (front model, fits, hand balances), `make_scan.py` (writes `data/scan.csv`, `data/no_loss.csv` and `data/with_loss.csv`, about ten, thirty and twenty minutes), `test_model.py`, `data/`.
