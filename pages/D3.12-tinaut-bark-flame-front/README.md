# D3.12: Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells

A bed of pine bark is lit on top and fed with air from below; the flame travels down, against the air. The page solves a one-dimensional front model with the front speed as an unknown and asks what the measured speed and the measured bed temperature behind the flame tell about the heat that the tube wall takes.

- **Structures:** `S5`, `S7`, `S10`, `S4`
- **Reference:** F. V. Tinaut, A. Melgar, J. F. Pérez, A. Horrillo, Fuel Processing Technology 89, 1076-1089 (2008), doi `10.1016/j.fuproc.2008.04.010` (journal page = PDF page + 1075). Works that the paper cites were not consulted. Mahapatra, Kumar and Dasappa (2016), Fuel Process. Technol. 145, 76-89, is a later paper on fronts in packed beds; it was not read for this page. Di Blasi and Branca (2013), Fuel 104, 847-860, was read on p. 858 only, for the sentence credited in the notebook.
- **Data:** Figs. 4 to 8 (measured points, digitised, tier 4) and Fig. 5 also 100 mm behind the front, and one height of the computed curves of Fig. 10; rows of a second program for checking; the page's own repeated fits (`make_scan.py`: `scan.csv`, `no_loss.csv`, `with_loss.csv`). Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The speed of a flame in a narrow bed of bark does not by itself tell how much heat the tube wall takes. The temperature of the bed behind the flame together with its fall points to a loss, but not to its size.** Tinaut et al. (2008) lit such a bed on top and let the flame travel down against the air; in one of their runs it moved at `13.5 mm/min`, and `145 mm` behind it thermocouples near the wall read about `900 K` and were falling. A one-dimensional model of the front meets that speed without any heat to the wall, but then, with this page's base inputs, the bed stays at 1142 <!-- claim: T145_none --> K and hardly cools. With heat loss the model can meet the speed, the temperature and the cooling together, but not with one loss only: in the fits found, the wall has taken 10 % <!-- claim: wl_C5_share_low --> to 20 % <!-- claim: wl_C5_share_wall_high --> of the heat by `60 mm` behind the front with a wall at room temperature, and up to 39 % <!-- claim: wl_C5_share_high --> with a tube that stores heat; the inputs behind this spread are not printed in the paper.

- **Against the message.** The other eight speeds favour the fit without loss (rms of ln speed ratio 0.100 <!-- claim: rms_lnV_none --> against 0.303 <!-- claim: rms_lnV_both -->).
- **The test.** Without loss no front <!-- claim: nl_both_count --> met both the bed temperature and its fall from `100 mm` to `145 mm` at any of the eight conditions; with loss, fronts did at seven <!-- claim: wl_conditions_met -->, all but C4. The count stays at seven <!-- claim: wl_met_low --> for the other readings of the fall in R6 (reading error, heat-transfer factor, band edges). It holds for the input sets tried, with a heat-transfer factor of at least about `0.02`.
- **The base fit** gives 27 % <!-- claim: share_both --> by `60 mm`, but falls by 100 <!-- claim: fall_base_fit --> K from `100 mm` to `145 mm` where 42 <!-- claim: fall_C5 --> K was measured. Over all fits at C5 to speed and temperature with that factor the share is from a few per cent <!-- claim: share_low --> to about half <!-- claim: share_high -->, smaller if the bed is hotter in the middle.
- **The paper** attributes the cooling in its model mainly to the wall (p. 1085). In its computed C5 profile 0.39 <!-- claim: paper_left_share --> of the heat released is in neither gas nor bed `30 mm` behind the flame, with unburnt CO and H2 counted; if that profile conserves heat, this went to the wall.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (front model, fits, hand balances), `make_scan.py` (writes `data/scan.csv`, `data/no_loss.csv` and `data/with_loss.csv`, about ten, thirty and twenty minutes), `test_model.py`, `data/`.
