# C2.3: ammonia synthesis, what Dyson and Simon's printed pellet model decides

Dyson and Simon (1968) print a Temkin-type rate law, the diffusion model of a spherical pellet and a polynomial for
its effectiveness factor (Eq 39, Table I) at three pressures, without a stated range. This page solves the printed
pellet model independently and asks where the polynomial reproduces it and where it must not be used.

- **Structures:** `S3` (steady 1-D spherical pellet BVP)
- **Reference:** D. C. Dyson and J. M. Simon, Ind. Eng. Chem. Fundam. 7(4), 605-610 (1968), doi 10.1021/i160028a013,
  read in full from the page images. The origin of the rate form, Temkin and Pyzhev (1940), was not consulted.
- **Data:** the printed constants and Table I, extracted from the page images (no figure is digitised)
- **Status:** planned in `models.yaml` until the maintainers publish it
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Eq 39 is a faithful summary of the printed pellet model in the middle of the conversion-temperature plane and must not
be used at its edges.** On a map fixed before the run, with a rule fixed before the run, under four readings of the two
inputs the paper does not state:

- Eq 39 lies within 0.02 <!-- claim: r3_agree_tolerance --> of the band of the readings at 110 <!-- claim: r3_agree_P150 -->, 105 <!-- claim: r3_agree_P225 -->
  and 127 <!-- claim: r3_agree_P300 --> of the 176 points at 150, 225 and 300 atm, and fails (0.10 <!-- claim: r3_fail_tolerance --> or more from the band, or
  outside the physical range) at 23 <!-- claim: r3_fail_P150 -->, 31 <!-- claim: r3_fail_P225 --> and
  15 <!-- claim: r3_fail_P300 -->. In the middle band of conversions it agrees at 48 <!-- claim: r3_agree_P150_mid -->, 46 <!-- claim: r3_agree_P225_mid --> and 45 <!-- claim: r3_agree_P300_mid --> and fails at 0 <!-- claim: r3_fail_P150_mid -->, 0 <!-- claim: r3_fail_P225_mid --> and 0 <!-- claim: r3_fail_P300_mid --> points.
  The map point nearest to its threshold is 25.9 <!-- claim: r3_min_margin_over_estimate --> grid-error estimates from it (largest estimate 3.2e-5 <!-- claim: r3_largest_grid_estimate -->).
- At the test condition of the notebook the effectiveness factor is 0.695120 <!-- claim: r2_xi_TC -->
  by three routes; the readings span 0.658981 <!-- claim: r2_band_low --> to 0.695120 <!-- claim: r2_band_high -->.
- Reading-free anchors: on the equilibrium line Eq 39 exceeds 1, which the pellet cannot, for temperatures lower than
  717.1 <!-- claim: r3_Tstar_P150 -->, 731.0 <!-- claim: r3_Tstar_P225 --> and 704.3 <!-- claim: r3_Tstar_P300 --> K.
- The paper's pressure statement holds at 80 <!-- claim: r4_p_trend_solve --> of 80 <!-- claim: r4_p_trend_n --> fixed
  points; its void-fraction statement is contradicted by its own Eq 33 at 528 <!-- claim: r4_eps_sign_negative --> of
  528 <!-- claim: r4_eps_sign_n --> map points.

## Numerical error

The finite-volume ladder at the test condition is second order and the largest grid-error estimate over the map is a
bound claim of the page; pymrm contributes the pellet solve, and the rate law, the equilibrium, Eq 39 and the
near-equilibrium limit are closed forms.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate law, equilibrium, Eq 39, the mapped pellet),
`closed_form.py` (second routes, root finders, check rows), `test_model.py`, `data/` (printed constants, Table I and
independent check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written
by the notebook.
