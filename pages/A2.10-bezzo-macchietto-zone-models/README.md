# A2.10: Bezzo and Macchietto (2004): zone models from a flow field, and the error they are judged by

Zone (compartment) models replace a computed flow field by well-mixed zones with the flows between them. The page tests the printed results of Bezzo and Macchietto's mixing example against their own definitions, works out what the lost spread does to the rate of a slow second-order reaction, and runs the same checks on zone models of a two-dimensional flow chosen by the page, on which pymrm solves the tracer.

- **Structures:** `S1` (zones: ordinary equations in time), `S6` (tracer on a two-dimensional grid)
- **Reference:** F. Bezzo and S. Macchietto, Computers and Chemical Engineering 28, 513-525 (2004), doi `10.1016/j.compchemeng.2003.08.010` (journal page = PDF page + 512). Part I of the paper (Bezzo, Macchietto and Pantelides) was not consulted.
- **Data:** Tables 1 and 2 as printed (the paper's own model results); two sections of the tracer field, DIGITISED from Figs. 5 and 6 by one reader; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A zone model replaces a computed flow field by well-mixed zones, here about a hundred, and Bezzo and Macchietto (2004) judge three such models by their root-mean-square difference from the field. **Seven <!-- claim: t1_count --> of the nine differences they print are smaller than the difference between the two printed standard deviations, by factors of 1.3 <!-- claim: sigma_factor_min --> to 3.6 <!-- claim: sigma_factor_max -->, although the printed definition always gives at least that much.** The cause is not established, and their conclusion on the spread stands: zones drawn from the tracer keep it best. The spread matters for reactions: by the printed means and standard deviations, a slow reaction between old and new fluid is 31 <!-- claim: rate_t100_case1 --> and 47 <!-- claim: rate_t100_case2 --> % faster than in the computed field after `100 s` (5 <!-- claim: rate_t300_case1 --> and 7 <!-- claim: rate_t300_case2 --> % after `300 s`) with zones drawn from the dissipation rate, and 12 <!-- claim: rate_t100_case3 --> % with zones drawn from the tracer. So compare the standard deviations as well as the error before you use a zone model for a reaction.

- **Which numbers.** Table 1 (p. 520) against the definitions on p. 517: all entries of Cases 1 and 2, and Case 3 at `100 s`. At the least favourable rounding the weakest ratio is 1.319 <!-- claim: t1_weakest -->. Case 3 at `200 s` and `300 s` is above its floor. In Table 2 (p. 522) 3 <!-- claim: t2_count --> of the four new columns are below it.
- **The drawn sections.** The two digitised sections at `200 s` agree with the printed standard deviations. Their differences from the CFD panels are 3.4 <!-- claim: sec_factor_min --> to 5.1 <!-- claim: sec_factor_max --> times the printed errors.
- **Readings that stay open:** one common factor of 3.7 <!-- claim: common_low --> to 8.6 <!-- claim: common_high -->, a forgotten square root, and an error of zone averages. The drawn sections fit neither of the last two well.
- **The mean gives another order.** Case 1 is closest in the tank mean at `200 s` and `300 s`, and the outlet of Case 3 between `100 s` and `200 s` is 0.058 <!-- claim: outlet_dev_3_200 --> too low.
- **On the chosen flow** (no number holds for the paper's tank) the floor is at most half the error of 100 square blocks, and with one zone per cell and no dispersion the rms error at `100 s` is 0.149 <!-- claim: cells_without_100 -->, against 0.016 <!-- claim: cells_with_100 --> with dispersion between the zones.
- **Misprints and conflicts in the paper.**
  - Table 2 (p. 522): the error of Case 2'' is printed as "0.335"; the printed relative error of "9.09" % needs `0.0335`.
  - Relative error: defined over the CFD mean (p. 517). Within rounding 5 <!-- claim: eps_r_as_defined --> of the nine entries of Table 1 follow that.
  - Third moment of Case 3 at `200 s`: "0.60" x `1e-2` in Table 1, "9.68" x `1e-3` in Table 2. The page uses neither.
  - Tolerances of Cases 1 and 2 (p. 519) are printed as "2.8 × 10 × 4", "5 × 10 × 2" and "5.2 × 10 × 4" m²/s³: an exponent is lost.
  - The caption of Table 2 says "Cases 2 and 5"; the columns and the text (p. 522) say Cases 2 and 3.
- **Limits.** The velocity field, the diffusivity and the zone network are not printed, so the paper's zone models cannot be rebuilt here. The rate numbers hold while conversion is small, with one reactant only in the old fluid and the other only in the new.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (table and section tests, the chosen flow and its pymrm operators, the zoning algorithm, zone models, reaction, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised sections and the check values, each with a provenance sidecar).
