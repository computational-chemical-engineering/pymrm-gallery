# A3.10: Rocha, Bravo and Fair (1993): structured-packing hydraulics and its flooding fold

Rocha, Bravo and Fair (1993) give the liquid holdup and the pressure drop of corrugated structured packings as two coupled equations. The effective gravity on the film falls to zero at a flooding pressure drop that is an input, `1025 Pa/m`. The page solves the pair, shows that it has two roots up to a fold and none beyond, locates the fold, and puts the paper's own calculated points and the measured flood loads against it. Hydraulics only.

- **Structures:** none (algebraic model)
- **Reference:** J. A. Rocha, J. L. Bravo and J. R. Fair, Ind. Eng. Chem. Res. 32(4), 641-651 (1993), doi `10.1021/ie00016a010` (journal page = PDF page + 640). Part 2 (mass transfer) and the sources of the measurements are cited by the paper, not consulted. The fold condition, the contraction ratio of the substitution, the slope and the elasticity are the page's own derivations, verified on the page.
- **Data:** Tables II to IV typed from the page images; calculated and measured points of Figs. 7 to 13 DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The model floods before the flooding pressure drop it is given. For the input `1025 Pa/m`, eq. 30 has two roots up to a fold and none beyond, and the fold comes at 541.6 <!-- claim: c4_aw_min --> to 822.1 <!-- claim: c4_aw_max --> Pa/m for the eight air/water packings of Table II at `0.007 to 0.035 m/s`, and at 626.6 <!-- claim: c4_di_min --> to 744.9 <!-- claim: c4_di_max --> Pa/m for the twelve distillation cases. A fold below the input is an identity of this model class; a fold below the `900-1200 Pa/m` that the paper reports for incipient flooding in most of its data is the result. The angle (`45°`) and the water properties (`20 °C`) are CHOSEN, because the paper prints neither; the largest air/water value is 814.7 <!-- claim: alt_15C_c4_aw_max --> Pa/m at `15 °C`, 828.5 <!-- claim: alt_25C_c4_aw_max --> at `25 °C` and 837.0 <!-- claim: alt_60deg_c4_aw_max --> at `60°`. It scales with the input: at `1200 Pa/m` the air/water folds reach 962.5 <!-- claim: alt_1200_c4_aw_max --> Pa/m.**

- **The points drawn at 1000 and 2000 Pa/m (`Figs. 7 and 8`) do not solve eq. 30.** `2000 Pa/m` makes the effective gravity negative. At `1000 Pa/m` the plotted gas load gives a dry pressure drop at least 1.883 <!-- claim: flag_excess_value --> times the one eq. 30 allows (2.065 <!-- claim: alt_15C_flag_excess_min --> at `15 °C`, 1.745 <!-- claim: alt_25C_flag_excess_min --> at `25 °C`).
- **Unresolved: the page's reading does not reproduce all of the paper's points.** Near flooding in distillation (Figs. 10 to 13), 7 <!-- claim: dist_beyond --> of the paper's own regular calculated points lie beyond the fold of eq. 30 at the printed conditions, 5 <!-- claim: dist_beyond_1pct --> of them by more than the reading error in gas load; 5 <!-- claim: dist_cells --> of the 12 folds fall between the last regular and the first flagged point. The page names no cause.
- **Where the calculated series stop depends on the unprinted water temperature.** The fold falls between the last regular and the first flagged point in 16 <!-- claim: c5_hits --> of the 16 air/water series at `20 °C`, in 9 <!-- claim: alt_15C_c5_hits --> at `15 °C` and in 9 <!-- claim: alt_25C_c5_hits --> at `25 °C`.
- **The recommended direct substitution**, started from the dry pressure drop, finds the lower root up to the fold and leaves the domain beyond it (36 <!-- claim: c10_leaves --> of the 36 runs beyond the fold, six starting values). At a fixed liquid load the curve has no inflection below the fold, so the flooding gas rate is the end of the curve.
- **The fold load is close to the measured one all the same.** It is within `10 %` of the measured gas load at `1025 Pa/m` in 9 <!-- claim: c13_within --> of 11 digitised series after interpolation; in 5 <!-- claim: c13_both --> it is within `10 %` of both bracketing markers and in 2 <!-- claim: c13_neither --> of neither. The air/water data were used to fit the model's constants, so those four series are no independent test.
- **Misprints and inconsistencies in the paper.**
  - Table II (p. 643): the upper bounds of the liquid load, `0.340` and `0.204 m/s`, are ten times the loads of the figures.
  - Fig. 6 (p. 646): the caption names eq. 4 for the calculations; the text (p. 647) says eq. 23. On p. 646 "eq 18" stands where eq. 20 is meant.
  - Fig. 9 (p. 648): the Gempak 4A series with the legend `0.035 m/s` lies below the `0.021 m/s` series and fits `0.014 m/s`.
  - Eqs. 27 and 28 (p. 647) switch at `0.055 N/m`, but their branches meet at 0.0453 <!-- claim: c15_meet --> N/m; probably a misprint for `0.045`. No fluid of the paper lies between.
  - Nomenclature (p. 651): A and B of eq. 23 are called dimensionless; both have dimensions.
  - Static holdup is called "usually very small" (p. 644); in eq. 16 at `0.007 m/s`, without gas and with the paper's factor `0.014`, its share of the total runs from 0.15148 <!-- claim: c14_min_value --> to 0.32403 <!-- claim: c14_max --> over the Table II packings.
- **Limits.** Every holdup and pressure drop of the paper is in a figure, so the comparisons rest on digitised points. The page does not test the accuracy of the pressure drop against measurements: the visible measured markers are a biased selection.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations, the fold, the `pymrm.newton` pair, the substitution, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (three tables, six digitised files and the check values, each with a provenance sidecar).
