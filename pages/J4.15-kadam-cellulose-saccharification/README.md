# J4.15: Kadam, Rydholm and McMillan (2004): what saccharification runs say about sugar inhibition

The page rebuilds a rate law for the enzymatic breakdown of cellulose to cellobiose and glucose, with adsorbed enzyme and inhibition by three sugars, from the printed equations and constants. It compares the law with the digitised time courses, writes out an exchange of constants that those runs hardly see, and computes what the exchange does when glucose is removed.

- **Structures:** `S1` (batch in time), `S10` (the adsorbed enzyme as an implicit algebraic balance)
- **Reference:** K. L. Kadam, E. C. Rydholm and J. D. McMillan, Biotechnol. Prog. 20(3), 698-705 (2004), doi `10.1021/bp034316x` (journal page = PDF page + 697). Related work: F. Scott et al., Bioresour. Technol. 177, 255-265 (2015), doi `10.1016/j.biortech.2014.11.062` (pp. 256, 259, 260 and 263 read); G. Sin, A. S. Meyer and K. V. Gernaey, Comput. Chem. Eng. 34, 1385-1392 (2010), doi `10.1016/j.compchemeng.2010.02.012` (abstract only).
- **Data:** drawn curves and measured points of Figs. 4 to 7 and 9, and Fig. 8, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Enzymes that turn cellulose into sugar are slowed by the sugar they make, and Kadam, Rydholm and McMillan (2004) fitted a rate law with this effect to their runs. Every time course in their paper starts above 4 <!-- claim: c4_min_start --> g/kg of glucose, where the fitted law is already strongly slowed, so the runs do not fix how fast the enzymes are at low sugar: make the inhibition constants of the two cellulose reactions ten times larger and their rate constants ten times smaller, or the reverse, and the calculated glucose moves by less than 0.2 <!-- claim: c5_change_div10 --> g/kg. This page then uses the law for glucose removal, which the paper does not calculate and its runs do not cover. With glucose held at `1 g/kg` all three sets of constants reach `75 %` conversion about ten <!-- claim: c15_gain_min --> <!-- claim: c15_gain_max --> times sooner than the standard run without removal. With no glucose at all their times differ by a factor of almost seventy <!-- claim: c16_held0_ratio -->, so these runs do not support a forecast of what is gained there.**

- **Hours at `1 g/kg`.** The sets give 14 <!-- claim: c16_held1_x10 --> to 17 <!-- claim: c16_held1_div10 --> h, against about 148 <!-- claim: c16_batch_printed --> h without removal. Refits to the measured points give 10 <!-- claim: c17_refit_hours_min --> to 21 <!-- claim: c17_refit_hours_max --> h with the first reaction's glucose constant up to `3 g/kg`, and 17 <!-- claim: c17_k10_hours_11 --> or 38 <!-- claim: c17_k10_hours_7 --> h at `10 g/kg` (eleven or seven constants free; rms 1.44 <!-- claim: c17_k10_rms_11 --> and 1.51 <!-- claim: c17_k10_rms_7 --> against up to 1.42 <!-- claim: c17_refit_rms_max --> g/kg). With the reactivity squared: 27 <!-- claim: c17_rs2_hours --> h.
- **Gain.** At `75 %` conversion the three sets gain 8.8 <!-- claim: c15_gain_min --> to 10.7 <!-- claim: c15_gain_max --> times, at `50 %` 5.8 <!-- claim: c15_gain50_min --> to 7.3 <!-- claim: c15_gain50_max --> times. The printed law misses the points by 1.7 <!-- claim: c9_points_rms --> g/kg (rms).
- **Credit.** Scott et al. (p. 259): correlated parameters can give sets with the same fit. Sin et al. (abstract) analysed identifiability. The exchange and removal case are this page's.
- **Curves missed.** `30 g/kg` glucose and `50 °C` (rms 1.76 <!-- claim: c18_glucose30_rms --> and 1.54 <!-- claim: c18_T50_rms --> g/kg). With `54` and `55 g/kg` cellulose at the first sample, not printed in the paper, the rms is 0.25 <!-- claim: c18_glucose30_s54_rms --> and 0.48 <!-- claim: c18_T50_s55_rms -->, though `54` worsens the `50 g/kg` glucose curve. Fig. 8's rate line is not reproduced, cause not established.
- **In print.** Eq. 2 uses the "dissociation constant" as an association constant. The Notation gives kg/(g h) for the third rate constant, but Eq. 5 needs 1/h. The caption of Fig. 8 (added xylose) refers to Fig. 5 (added glucose).
- **Limits.** The enzyme split is fitted to Fig. 4; first sugars are read from figures. The authors call temperature a key limitation (p. 704). Other loadings are untested.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the second route, the refits and the studies), `test_model.py`, `data/` (three digitised files and the check values, each with a provenance sidecar).
