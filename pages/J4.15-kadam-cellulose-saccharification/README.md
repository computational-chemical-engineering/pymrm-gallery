# J4.15: Kadam, Rydholm and McMillan (2004): what saccharification runs say about sugar inhibition

The page rebuilds a rate law for the enzymatic breakdown of cellulose to cellobiose and glucose, with adsorbed enzyme and inhibition by three sugars, from the printed equations and constants. It compares the law with the digitised time courses, writes out an exchange of constants that those runs hardly see, and computes what the exchange does when glucose is removed.

- **Structures:** `S1` (batch in time), `S10` (the adsorbed enzyme as an implicit algebraic balance)
- **Reference:** K. L. Kadam, E. C. Rydholm and J. D. McMillan, Biotechnol. Prog. 20(3), 698-705 (2004), doi `10.1021/bp034316x` (journal page = PDF page + 697). Related work: F. Scott et al., Bioresour. Technol. 177, 255-265 (2015), doi `10.1016/j.biortech.2014.11.062` (pp. 256, 259, 260 and 263 read); G. Sin, A. S. Meyer and K. V. Gernaey, Comput. Chem. Eng. 34, 1385-1392 (2010), doi `10.1016/j.compchemeng.2010.02.012` (not read; its result as Scott et al., p. 256, report it).
- **Data:** drawn curves and measured points of Figs. 4 to 7 and 9, and Fig. 8, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Enzymes that turn cellulose into sugar are slowed by the sugar they make, and Kadam, Rydholm and McMillan (2004) fitted a rate law with this effect to their runs. Every time course in their paper starts above 4 <!-- claim: c4_min_start --> g/kg of glucose, where the fitted law is already strongly slowed, so the runs do not fix how fast the enzymes are at low sugar: make the inhibition constants of the two cellulose reactions ten times larger and their rate constants ten times smaller, or the reverse, and the calculated glucose moves by less than 0.2 <!-- claim: c5_change_div10 --> g/kg. This page then uses the law for glucose removal, which the paper does not calculate and its runs do not cover. With glucose held at `1 g/kg` all three sets of constants reach `75 %` conversion about ten <!-- claim: c15_gain_min --> <!-- claim: c15_gain_max --> times sooner than the standard run without removal, but with constants refitted to the measured points the gain ranges at least from 5.5 <!-- claim: c17_k10_gain_7 --> to 21 <!-- claim: c17_refit_gain_max --> times. With no glucose at all the times of the three sets differ by a factor of almost seventy <!-- claim: c16_held0_ratio -->, so these runs do not support a forecast of what is gained there.**

- **Hours at `1 g/kg`.** The three sets need 14 <!-- claim: c16_held1_x10 --> to 17 <!-- claim: c16_held1_div10 --> h, against about 148 <!-- claim: c16_batch_printed --> h without removal. The refits need about 10 <!-- claim: c17_refit_hours_min --> to 38 <!-- claim: c17_k10_hours_7 --> h, and longer than 148 h without removal. That is no upper limit: larger inhibition constants can give longer times. A law with the cellulose reactivity squared gives 27 <!-- claim: c17_rs2_hours --> h.
- **Gain.** At `75 %` conversion the three sets gain 8.8 <!-- claim: c15_gain_min --> to 10.7 <!-- claim: c15_gain_max --> times, at `50 %` 5.8 <!-- claim: c15_gain50_min --> to 7.3 <!-- claim: c15_gain50_max --> times.
- **Fit.** The printed law misses the measured points by 1.7 <!-- claim: c9_points_rms --> g/kg (rms), and the paper's curves for `30 g/kg` glucose and `50 °C` by 1.76 <!-- claim: c18_glucose30_rms --> and 1.54 <!-- claim: c18_T50_rms --> g/kg. With `54` and `55 g/kg` cellulose at the first sample, chosen to fit because the paper prints none, these two are met within 0.25 <!-- claim: c18_glucose30_s54_rms --> and 0.48 <!-- claim: c18_T50_s55_rms --> g/kg, but `54` makes the `50 g/kg` glucose curve worse.
- **Credit.** Scott et al. (p. 259) write that sets of correlated constants can fit equally well. The exchange and the removal case are this page's.
- **Copying the constants.** Use the adsorption constants as association constants in kg/g (Eq. 2), and the third rate constant in 1/h (Table 1, not the Notation).
- **Limits.** All time courses have one solids level and one enzyme loading. The enzyme split is fitted to Fig. 4. The authors call temperature a key limitation (p. 704).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the second route, the refits and the studies), `test_model.py`, `data/` (three digitised files and the check values, each with a provenance sidecar).
