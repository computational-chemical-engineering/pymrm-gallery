# C2.3: ammonia synthesis, what Dyson and Simon's printed pellet model decides

Dyson and Simon (1968) print a Temkin-type rate law, the diffusion model of a spherical pellet and a polynomial for
its effectiveness factor (Eq 39, Table I) at three pressures, without numerical temperature and conversion limits.
This page solves the printed pellet model independently and asks where the polynomial agrees with it on the tested map.

- **Structures:** `S3` (steady 1-D spherical pellet BVP)
- **Reference:** D. C. Dyson and J. M. Simon, Ind. Eng. Chem. Fundam. 7(4), 605-610 (1968), doi 10.1021/i160028a013,
  read in full from the page images. The origin of the rate form, Temkin and Pyzhev (named in the abstract, not in the reference list; 1940 is the catalogue's citation), was not consulted.
- **Data:** the printed constants and Table I, extracted from the page images (no figure is digitised)
- **Status:** planned in `models.yaml` until the maintainers publish it
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Eq 39 agrees with the pellet-model band at nearly all sampled middle-conversion points, and most failures occur at low
temperatures near equilibrium or at high temperatures and low conversion.** On a map fixed before the run, with a rule
fixed before the run, under four readings of the two inputs the paper does not state:

- Eq 39 lies within 0.02 <!-- claim: r3_agree_tolerance --> of the band of the readings at 110 <!-- claim: r3_agree_P150 -->, 105 <!-- claim: r3_agree_P225 -->
  and 127 <!-- claim: r3_agree_P300 --> of the 176 points at 150, 225 and 300 atm, and fails (0.10 <!-- claim: r3_fail_tolerance --> or more from the band, or
  outside the physical range) at 23 <!-- claim: r3_fail_P150 -->, 31 <!-- claim: r3_fail_P225 --> and
  15 <!-- claim: r3_fail_P300 -->. In the middle band of conversions it agrees at 48 <!-- claim: r3_agree_P150_mid -->, 46 <!-- claim: r3_agree_P225_mid --> and 45 <!-- claim: r3_agree_P300_mid --> and fails at 0 <!-- claim: r3_fail_P150_mid -->, 0 <!-- claim: r3_fail_P225_mid --> and 0 <!-- claim: r3_fail_P300_mid --> points.
  Across the map, the smallest ratio of a deciding margin to its point's grid-error estimate is 25.9 <!-- claim: r3_min_margin_over_estimate --> (largest estimate 3.2e-5 <!-- claim: r3_largest_grid_estimate -->).
- At the test condition of the notebook the effectiveness factor is 0.695120 <!-- claim: r2_xi_TC -->
  by three routes, at the upper end of the reading band from 0.658981 <!-- claim: r2_band_low --> to 0.695120 <!-- claim: r2_band_high -->.
- In the mapped temperature range, Eq 39 exceeds 1 on the equilibrium line for temperatures lower than 717.1 <!-- claim: r3_Tstar_P150 -->,
  731.0 <!-- claim: r3_Tstar_P225 --> and 704.3 <!-- claim: r3_Tstar_P300 --> K. The pellet's near-equilibrium limit is
  below 1.
- The paper's pressure trend holds for A2a/A3a at 80 <!-- claim: r4_p_trend_solve --> of 80 <!-- claim: r4_p_trend_n -->
  fixed points. With the Eq 33 rate scaling and A2a/A3a, the solve gives lower effectiveness factors at the larger of
  the two tested void fractions than at the smaller at 528 <!-- claim: r4_eps_sign_negative --> of
  528 <!-- claim: r4_eps_sign_n --> map points, contrary to the paper's void-fraction trend.

## Numerical error

The finite-volume ladder at the test condition is second order and the largest grid-error estimate over the map is a
bound claim of the page; pymrm contributes the pellet solve, and the rate law, the equilibrium, Eq 39 and the
near-equilibrium limit are closed forms.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate law, equilibrium, Eq 39, the mapped pellet),
`closed_form.py` (second routes, root finders, check rows), `test_model.py`, `data/` (printed constants, Table I and
independent check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written
by the notebook.
