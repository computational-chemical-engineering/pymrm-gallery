# A2.9: Baldyga and Bourne (1989): micromixing-limited selectivity from engulfment alone

Two unmixed solutions react while they mix. Baldyga and Bourne (1989) let a zone of fresh feed grow by engulfing its surroundings at the rate `E = 0.05776 (eps/nu)^(1/2)`; the product distribution of two competing reactions follows from E and one rate constant. The page rebuilds the model from its two papers, recomputes their printed results, studies the number of feed parts, and tests the papers' statements on reactor type, added product and volume ratio.

- **Structures:** `S1` (initial value problems in the age of a feed part and in the feed)
- **Reference:** J. Baldyga and J. R. Bourne, The Chemical Engineering Journal 42, 83-92 (Part I, doi `10.1016/0300-9467(89)85002-6`) and 93-101 (Part II, doi `10.1016/0300-9467(89)85003-8`), 1989. The 1984 papers on the engulfment, deformation and diffusion (EDD) model are cited by the paper, not consulted.
- **Data:** the authors' printed model results, not measurements (tier 6), and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The engulfment model is complete as printed: 126 <!-- claim: c1_within_unit --> of the 130 <!-- claim: c1_total --> printed results that can be recomputed come back within one unit of the last digit. The authors say that `20` feed parts are too few for three figures but acceptable at the experimental accuracy of `0.004`. The page puts numbers on that: the error is first order in 1/sigma, and at `sigma = 20` it reaches 0.0045 <!-- claim: c10_value_a10 --> at `a = 10` and 0.0035 <!-- claim: c10_value_a50 --> at `a = 50` for `n = 1.05`, so their sentence holds at `a = 50` and is missed by a little at `a = 10`. In a stirred tank at steady state sigma drops out. Their ranking of reactors, printed for one stoichiometric ratio, holds at all 133 <!-- claim: c14_batch_semi --> conditions scanned.**

- **What the verdict on sigma rests on.** The `0.004` is the authors' analytical error of a measured selectivity. The largest error equals it at `a` = 17.5 <!-- claim: c10_flip_a --> for `n = 1.05`, and at `n` = 1.13 <!-- claim: c10_flip_n --> for `a = 10`. The authors also give sigma a physical meaning, the feed time over the bulk mixing time (Part I, Eq. 30); then a finite sigma is part of the model and not an error.
- **The entries that miss.** Part II Table 2 prints `0.1449` for the stirred tank at `a = 10`; it lies 8.2 <!-- claim: c2_slip_value --> half units from the computed value and is likely a slip, not proved. Three isomer fractions of Part II Table 1 miss by a little more than one unit and come back for inputs close to the printed ones.
- **What cannot be recomputed.** 60 <!-- claim: c1_not_computed --> selectivities of Part I (Tables 1 and 3 to 7) need the EDD layer velocity or equilibrium constants that are not printed. The condition on the Schmidt number is quoted, not tested.
- **Misprints.** Part I: Eq. 29 has alpha for a in the denominator; p. 88 pairs `M = 50` with `Da-bar = 0.1358`, which belongs to `M = 100`. Part II: the footnote `F = 0.105` of Table 2 holds for `a = 10` only; problem 1 (c) repeats `M = 50`.
- **Ranking.** Stirred tank above batch above semi-batch on the scan. The smallest ratio of tank to batch is 1.0000275 <!-- claim: c14_ratio_tank -->, resolved numerically and far below any measurement. Self-engulfment raises the batch selectivity by a factor of at least 1.24 <!-- claim: c15_value --> in the four printed cases.
- **Volume ratio.** "The effect of a is rather weak" (Part II, p. 100) fits high Da-bar; at `Da-bar = 0.005` the yield of Q rises by a factor of 1.70 <!-- claim: c18_value --> from `a = 10` to `50`.
- **Instantaneous first reaction.** With the printed rate constants the assumption moves the selectivity by up to 0.00135 <!-- claim: c20_max_value -->, below the analytical error but in the third printed decimal.
- **Limits.** No comparison with experiment is made here or in the papers. The ranking is a scan on a CHOSEN grid.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (one feed part, the reactors, the limit of many parts, the closed form, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed results, the quoted Table 4 of Part I and the check values, each with a provenance sidecar).
