# D3.12: Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells

A bed of pine bark is lit on top and fed with air from below; the flame travels down, against the air. The page solves a one-dimensional front model with the front speed as an unknown and asks what the measured speed and the measured bed temperature behind the flame tell about the heat that the tube wall takes.

- **Structures:** `S5`, `S7`, `S10`, `S4`
- **Reference:** F. V. Tinaut, A. Melgar, J. F. Pérez, A. Horrillo, Fuel Processing Technology 89, 1076-1089 (2008), doi `10.1016/j.fuproc.2008.04.010` (journal page = PDF page + 1075). Works that the paper cites were not consulted. Mahapatra, Kumar and Dasappa (2016), Fuel Process. Technol. 145, 76-89, is a later paper on fronts in packed beds; it was not read for this page.
- **Data:** Figs. 4 to 8 (measured points, digitised, tier 4) and Fig. 5 also 100 mm behind the front, and one height of the computed curves of Fig. 10; rows of a second program for checking; the page's own repeated fits (`make_scan.py`: `scan.csv`, `no_loss.csv`). Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The speed of a flame in a narrow bed of bark does not by itself tell how much heat the tube wall takes. That the bed cools behind the flame points to a loss, but not to its size.** Tinaut et al. (2008) lit such a bed on top and let the flame travel down against the air; in one of their runs it moved at `13.5 mm/min`, and `145 mm` behind it thermocouples near the wall read about `900 K` and were falling. A one-dimensional model of the front meets that speed without any heat to the wall, but then the bed stays at 1142 <!-- claim: T145_none --> K and hardly cools. Fitted to the speed and to the `900 K`, the wall has taken 27 % <!-- claim: share_both --> of the heat by `60 mm` behind the front with the base inputs of this page, and from a few per cent <!-- claim: share_low --> to about half <!-- claim: share_high --> of it in the other cases tried.

- **Against the message.** The other eight speeds favour the fit without wall loss (rms of ln speed ratio 0.100 <!-- claim: rms_lnV_none --> against 0.303 <!-- claim: rms_lnV_both -->), but it is 230 <!-- claim: rms_T_none --> K off in the other seven bed temperatures.
- **The test.** Without loss to the wall no front <!-- claim: nl_both_count --> met both the bed temperature and its fall from `100 mm` to `145 mm`, at any of the eight conditions, with the heat-transfer factor at least about `0.02`; input sets tried, not all possible ones.
- **Share window.** By `145 mm` the wall has taken 0.55 <!-- claim: share145_both --> and 0.77 <!-- claim: share145_strong --> of the heat in the two fits with loss.
- **What the paper says.** It attributes the cooling of its model to the wall (p. 1085). The label "6xGas-wall" in its Fig. 12 can be read in two ways: about 1 <!-- claim: fig12_share_low --> or 38 % <!-- claim: fig12_share_high --> of the heat released. Its 0.39 <!-- claim: paper_left_share --> is heat in neither gas nor bed `30 mm` behind the flame (this page's fit: 0.12 <!-- claim: share30_both -->), not a wall loss.
- **Limits.** The paper's model cannot be rebuilt from the paper alone. Sensors sit `5 mm` from the wall. Fig. 5b and 5c are the same panel.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (front model, fits, hand balances), `make_scan.py` (writes `data/scan.csv` and `data/no_loss.csv`, about ten minutes and about 30 minutes), `test_model.py`, `data/`.
