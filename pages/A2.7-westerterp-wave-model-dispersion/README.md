# A2.7: Westerterp, Dil'man and Kronberg (1995): the wave model for longitudinal dispersion, tested term by term on the laminar tube reactor

The page solves the paper's wave model (two first-order equations for the mean concentration and the dispersion flux, with conditions at the inlet only) for an isothermal reactor in laminar flow, and judges it against the paper's own Eq. 3, the resolved tube. The two terms that Eq. 22 adds to the dispersion equation are switched separately.

- **Structures:** `S5` (convection only, two streams), `S6` (the resolved tube)
- **Reference:** K. R. Westerterp, V. V. Dil'man and A. E. Kronberg, AIChE J. 41(9), 2013-2028 (1995), doi `10.1002/aic.690410902` (journal page = PDF page + 2012). Kronberg, Benneker and Westerterp compare the model with the resolved tube in AIChE J. 42(11), 3133-3145 (1996), doi `10.1002/aic.690421113` (journal page = PDF page + 3132). The other sequel, by Westerterp, Dil'man, Kronberg and Benneker, is AIChE J. 41(9), 2029 (1995), doi `10.1002/aic.690410903`.
- **Data:** none digitised; the 1995 paper has no table or figure (tier 6, analytical). `data/check_values.csv` holds check values from a separate script; most use the same kind of scheme as the page and guard the transcription.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In a laminar tube reactor with a fast first-order reaction, the wave model gives the mixing-cup outlet to within 2.2 % <!-- claim: t_wave_limit --> of the feed, where Taylor-Aris dispersion is off by up to 14 % <!-- claim: t_disp_limit -->. Most of that gain comes from one term, the reaction rate in the flux equation: Taylor-Aris dispersion with the rate put into its coefficient, `D_e/(1 + k a²/15D)`, stays within 2.8 % <!-- claim: t_rateonly_limit -->, and none of the three has a fitted number. For an error below `1 %` of the feed, Taylor-Aris dispersion is good enough up to `K = k a²/D` = 7.1 <!-- claim: K_1pct_disp -->, with the rate in its coefficient up to 13.6 <!-- claim: K_1pct_rateonly -->, and the wave model up to 59.9 <!-- claim: K_1pct_wave -->. For a first-order reaction the two flux derivatives are needed at high conversion or when the area mean is read at the outlet; for the mixing cup of a second-order reaction with `K = k c0 a²/D` above about 16.1 <!-- claim: c22_K --> the rate in the coefficient alone has the smaller largest error. The price of two velocities is a tracer front that arrives as two jumps.**

- **Relative error.** For outlets above `1 %` of the feed, the rate in the coefficient is worse than plain Eqs. 1-2 below K = 36.7 <!-- claim: K_rel_1pct -->.
- **One inconsistency in the paper** (p. 2024): the pair Eq. 42 and `v1`. The coefficient of `q'' j²/2` that follows from Eqs. 12 and 40 is 0.07619 <!-- claim: c14_coeff_direct -->; the printed pair gives -0.07619 <!-- claim: c14_coeff_printed -->. A minus sign in either repairs it. The three printed constants of the laminar tube and Eq. 41 are right. The 1996 paper prints the same sign with `v = 7ū/1,558`. Neither pair of printed constants gives the authors' own refined curve (its Fig. 3); the direct coefficient does: from `X2 = 10` to `20` the computed ratio to the tube differs from 1 by about 0.10 % <!-- claim: c25_fig3_dev -->.
- **Limits.**
  - A statement about Eq. 3, which has no axial molecular diffusion. A real tube needs `K << Da Pe` and `K << Pe²`.
  - The printed `u_a = ubar/4` does not help a fast reaction: with `u_a = 0` the worst error is 1.30 % <!-- claim: c7_ua0 -->.
  - A dispersion coefficient refitted for each rate constant does better than the wave model at `K = 500`: 0.86 % <!-- claim: c10_best_K500 --> against 1.83 % <!-- claim: t_wave_K500 -->.
  - With the area mean as outlet the wave model's worst error is 5.1 % <!-- claim: mean_wave_limit -->.
  - The curve of Eq. 1 on an open line is closer to the tube's step response at its worst point from t = 0.0175 <!-- claim: c19_from --> to 0.510 <!-- claim: c19_to --> `a²/D`.
- **Credit.** That Taylor-Aris dispersion fails in this reactor was known before 1995 (the paper cites the work). Kronberg, Benneker and Westerterp (1996) made the comparison with the resolved reactor for first- and second-order reactions; the page recomputes it and claims no novelty for it. The closed solution of the wave model for a first-order reaction, and its limit of two plug flows for a fast one, are printed in the 1995 sequel (Eqs. 11, 12, 15 and 16).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the finite-volume models, the closed and spectral solutions, the fronts, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the check values with their provenance sidecar).
