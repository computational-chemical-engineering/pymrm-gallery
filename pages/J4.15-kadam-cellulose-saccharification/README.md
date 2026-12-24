# J4.15: Kadam, Rydholm and McMillan (2004): what saccharification runs say about sugar inhibition

The page rebuilds a rate law for the enzymatic breakdown of cellulose to cellobiose and glucose, with adsorbed enzyme and inhibition by three sugars, from the printed equations and constants. It compares the law with the digitised time courses, writes out an exchange of constants that those runs hardly see, and computes what the exchange does when glucose is removed.

- **Structures:** `S1` (batch in time), `S10` (the adsorbed enzyme as an implicit algebraic balance)
- **Reference:** K. L. Kadam, E. C. Rydholm and J. D. McMillan, Biotechnol. Prog. 20(3), 698-705 (2004), doi `10.1021/bp034316x` (journal page = PDF page + 697). Related work: F. Scott et al., Bioresour. Technol. 177, 255-265 (2015), doi `10.1016/j.biortech.2014.11.062` (pp. 256 and 259 read); G. Sin, A. S. Meyer and K. V. Gernaey, Comput. Chem. Eng. 34, 1385-1392 (2010), doi `10.1016/j.compchemeng.2010.02.012` (abstract only).
- **Data:** drawn curves and measured points of Figs. 4 to 7 and 9, and Fig. 8, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Kadam, Rydholm and McMillan (2004) fitted a rate law in which sugars slow the enzymes that turn cellulose into sugar. The glucose inhibition constants of its two cellulose reactions are `0.1` and `0.04 g/kg`, while every time course they draw starts above 4 <!-- claim: c4_min_start --> g/kg of glucose, so these runs fix at most products of a rate constant and an inhibition constant: make all inhibition constants of these two reactions ten times larger and their rate constants ten times smaller, or the reverse, and the calculated glucose of the eight runs moves by less than 0.2 <!-- claim: c5_change_div10 --> g/kg. The gain from holding glucose at `1 g/kg` hardly depends on this exchange: the law then reaches `75 %` conversion in 14 <!-- claim: c16_held1_x10 --> to 17 <!-- claim: c16_held1_div10 --> h instead of 148 <!-- claim: c16_batch_x10 --> to 150 <!-- claim: c16_batch_div10 --> h. What the exchange leaves open is the gain below that level: with no glucose at all the three sets give 0.1 <!-- claim: c16_held0_x10 -->, 0.9 <!-- claim: c16_held0_printed --> and 7 <!-- claim: c16_held0_div10 --> h.**

- **Condition.** This uses the printed form of the law outside its data: `1 g/kg` is below every glucose level in the time courses. The hours become about 10 <!-- claim: c17_refit_hours_min --> to 21 <!-- claim: c17_refit_hours_max --> h when the other constants are refitted to the points, and 27 <!-- claim: c17_rs2_hours --> h with the reactivity squared.
- **Credit.** That constants of this model are correlated is in Sin et al. (abstract) and Scott et al. (p. 259).
- **Not reproduced, cause not established.** The `30 g/kg` glucose curve (rms 1.76 <!-- claim: c18_glucose30_rms --> g/kg), the `50 °C` curve (rms 1.54 <!-- claim: c18_T50_rms --> g/kg) and the rate line of Fig. 8.
- **Misprints and conflicts.** Table 1 (p. 701) and the Notation (p. 704) give units of the rate constants of the two cellulose reactions that differ by a factor `1000`; the adsorption constant is called a dissociation constant but Eq. 2 uses it as an association constant; the caption of Fig. 8 (a xylose run) refers to Fig. 5, where Fig. 6 is the xylose run.
- **Limits.** The split of the protein over the two enzymes is not printed and is fitted to Fig. 4; the sugars of the first sample are read from the figures. Nothing here tests other solids or enzyme loadings.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the march, the second route, the refits and the studies), `test_model.py`, `data/` (three digitised files and the check values, each with a provenance sidecar).
