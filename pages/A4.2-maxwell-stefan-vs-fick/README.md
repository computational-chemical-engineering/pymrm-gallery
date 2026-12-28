# A4.2: Maxwell–Stefan vs Fick for multicomponent mixtures

**When hydrogen, nitrogen and carbon dioxide interdiffuse in a closed cell at 35.2 °C
and 1 atm, the Maxwell–Stefan equations and Fick's law with a full matrix of
diffusivities that follows the composition are the same model. One effective
diffusivity per species, from Wilke's formula, is another model, and it is further from
the measurements.** The mean error in the nitrogen difference between the two bulbs,
over the start and the four later sampling times of the runs in Fig. 2 of Duncan and Toor, one of their
five sets of ternary runs, is 1.4 % <!-- claim: n2_diff_err_ms --> (mole %) for
Maxwell–Stefan, with pair diffusivities from the literature and nothing fitted to these runs. With
Wilke's formula and the same pair diffusivities it is 9.1 % <!-- claim: n2_diff_err_wilke --> when nitrogen has its own
Fick law and carbon dioxide is taken by difference, 3.4 % <!-- claim: n2_diff_err_wilke_elim_n2 --> with nitrogen by difference,
and 2.7 % <!-- claim: n2_diff_err_wilke_correction --> when a correction flux makes the fluxes sum to zero. In the first of these
three forms nitrogen cannot move against its own gradient, which it does in the
measurements; in the other two it can.

Reproduces the bulk-fluid core of Krishna & Wesselingh (1997), *The
Maxwell–Stefan approach to mass transfer*, Chem. Eng. Sci. 52(6) 861–911
([doi:10.1016/S0009-2509(96)00458-7](https://doi.org/10.1016/S0009-2509(96)00458-7)):
the two worked matrix examples, and the demonstration that the Maxwell–Stefan formulation and the
generalized Fick matrix `[D] = [B]^-1 [Gamma]` are two bookkeepings of the same physics. Beside them
the page runs the scalar law with the diffusivities of the review's eq. (32), with each of the three
species by difference in turn and with a correction flux. For the runs used here Duncan
and Toor (1962, p. 41) report osmotic diffusion, reverse diffusion and a diffusion barrier of nitrogen.

## Headline

- **The printed worked examples, recomputed.** The ideal-gas `[D]` to
  1.03 % <!-- claim: ex1_fick_matrix_maxdev --> per element and `[B]` to
  3.53 % <!-- claim: ex1_b_maxdev --> (its most heavily rounded element); the
  non-ideal triple closes on `[D] = [B]^-1 [Gamma]` to
  1.65 % <!-- claim: ex2_identity_maxdev --> once the sign of the printed `B12`
  is corrected. As printed it misses by 75.1 % <!-- claim: ex2_as_printed_maxdev -->,
  and the rival reading (the typo in `B21`) by
  301.6 % <!-- claim: ex2_rival_b21_maxdev -->. A back-solve from `B11`, `B21`,
  `B22` alone returns the diffusivities
  3.375e-9 <!-- claim: d12_backsolved -->, 2.507e-9 <!-- claim: d13_backsolved -->
  and 1.661e-9 <!-- claim: d23_backsolved --> m²/s and predicts
  `B12` = +0.0359e9 <!-- claim: b12_backsolved -->: the printed magnitude within
  rounding, which allows 3.1 % <!-- claim: b12_backsolve_rounding_dev -->, and the opposite sign.
- **One physics, two bookkeepings, tested by a route that could fail.** The raw
  friction balances with the `sum(J) = 0` bootstrap, sharing no code with the
  `[B]` route, reproduce `[D](x)` over a fixed random sample of compositions to at most
  1e-9 <!-- claim: fick_matrix_independent_maxdev --> and the whole two-bulb
  transient to at most 1e-10 <!-- claim: ms_independent_equivalence --> in mole
  fraction; Maxwell–Stefan is invariant to the eliminated species to at most
  1e-10 <!-- claim: ms_elimination_spread -->.
- **Against the Duncan–Toor measurements** (the `A4.9` dataset, 30 <!-- claim: n_exp_points -->
  points): mean absolute deviation
  0.56 % <!-- claim: mean_abs_dev_ms --> (mole %) for Maxwell–Stefan and
  3.04 % <!-- claim: mean_abs_dev_wilke --> for the Wilke scalar law with CO₂
  eliminated; without the t = 0 points
  0.70 % <!-- claim: mean_abs_dev_ms_after_t0 --> and
  3.80 % <!-- claim: mean_abs_dev_wilke_after_t0 -->. Over the 24 <!-- claim: n_paired_points --> points after t = 0 (the
  t = 0 points are the initial condition, paired difference exactly zero) the
  paired difference is 3.10 % <!-- claim: mean_abs_dev_wilke_minus_ms -->
  with a standard error of 0.55 % <!-- claim: mean_abs_dev_wilke_minus_ms_se -->
  (points taken as independent). On the nitrogen bulb difference (5 <!-- claim: n_n2_points -->
  paired times): 1.38 % <!-- claim: n2_diff_err_ms -->
  against 9.07 % <!-- claim: n2_diff_err_wilke -->; over the 4 <!-- claim: n_paired_n2_points -->
  times after t = 0 the paired difference is
  9.61 % <!-- claim: n2_diff_err_wilke_minus_ms --> with standard error
  1.50 % <!-- claim: n2_diff_err_wilke_minus_ms_se -->. Nothing fitted.
- **The scalar law needs a repair, and the answer depends on it.** Its mean deviation is
  1.43 % <!-- claim: mean_abs_dev_wilke_elim_n2 --> with N₂ eliminated and
  4.40 % <!-- claim: mean_abs_dev_wilke_elim_h2 --> with H₂ eliminated. Applied
  to all three species its fluxes miss `sum(J) = 0` by
  104.8 % <!-- claim: wilke_closure_defect --> of the largest flux. With a correction
  flux on all three species the mean deviation is
  1.22 % <!-- claim: mean_abs_dev_wilke_correction -->, and nitrogen crosses zero at
  1.31 <!-- claim: wilke_correction_point_o_time_h --> h with a barrier at
  8.15 <!-- claim: wilke_correction_barrier_time_h --> h and a bulb difference of
  0.0912 <!-- claim: wilke_correction_barrier_dx -->.
- **The anomalies, root-found in time.** Point O (zero N₂ difference) at
  0.959 <!-- claim: n2_point_o_time_h --> h, the diffusion barrier (zero N₂
  flux) at 7.504 <!-- claim: n2_barrier_time_h --> h with a bulb difference of
  0.1231 <!-- claim: n2_barrier_dx -->, extrapolated to zero step. The review's frozen-matrix estimate of
  the initial flux ratio is off by 6.7 % <!-- claim: frozen_matrix_ratio_error -->;
  its nitrogen flux is 0.54 <!-- claim: review_j2_over_full --> of the full solve, because it uses
  half the difference between the bulbs. The review's Fig. 18 is for a run with practically equal
  nitrogen in both bulbs, whose barrier is at 6.66 <!-- claim: review_run_barrier_time_h --> h here.

The mean deviation against the measurements is the number page `A4.9` already
publishes (same discretisation, grid and dataset), so it confirms a faithful port, not
an independent corroboration.

## Numerics

The capillary is quasi-steady; the bulbs are marched by backward Euler. Grid
and time errors are measured apart: the grid order on the steady capillary
alone, 2.03 <!-- claim: grid_order --> at worst on five nested grids, with
`J2/J1` on the production grid
3.3e-5 <!-- claim: grid_error_ratio_nz40 --> (relative) from its Richardson
limit; the time order on bulb-1 N₂ at step times common to a five-level step
ladder, 0.92 <!-- claim: time_order --> at worst, approaching 1 from below;
halving the production step moves bulb-1 N₂ by
1.48e-4 <!-- claim: timestep_sensitivity -->. Both are far inside the
digitisation error of the data.

## What pymrm adds

The capillary solve: `construct_grad` with `shapes_d` for the moving bulb
compositions, `construct_boundary_value_matrices` for the end-face compositions,
`construct_div`, `NumJac`, `newton`, and `pymrm.checks` for the refinement
ladders and the roots in time. The solver is the `A4.9` page's; the page's own
contribution sits at the formulation level (the friction-system route, the
elimination test, three forms of the scalar law side by side, the B12 sign).

Without a net flux, a scalar law with a positive diffusivity cannot move a species at
zero gradient or against its own gradient. This holds for a species that carries the law
itself. It does not hold for a species taken by difference, nor when a correction flux is
added to all species. Duncan and Toor (1962, p. 38) state that the effective diffusivity of a component is zero,
singular or negative at the three phenomena, and note that Wilke's method 2, as modified
by Toor, shows them and his method 1 does not. Method 2 puts the flux ratios into the
diffusivity; it is neither of the two repairs run here.

## Files

- `index.py` / `index.ipynb`: the page (paired by jupytext).
- `model.py`: the flux closures, the friction-system route, the operators and
  the capillary and bulb solvers.
- `test_model.py`: one Maxwell–Stefan transient against the stored deviation.
- `data/krishna-wesselingh-1997-worked-examples.csv`: the printed values of the
  two worked examples, transcribed from high-resolution renders (tier 6, the authors'
  own computations; provenance in the sidecar).
- The experimental comparison loads the digitised Duncan & Toor dataset
  published with page `A4.9` cross-page; nothing was re-digitised.

## Corrections

- 2026-12-28: "For a binary mixture there is one diffusion coefficient and everyone agrees what it means." That holds for
  ideal mixtures. In a non-ideal binary mixture the Fick and the Maxwell–Stefan value differ by the thermodynamic factor
  (review, p. 867).
- 2026-12-28: called the Maxwell–Stefan diffusivity "one drag coefficient" per pair. It is an inverse drag coefficient, and
  `[B]`, called the "inverted-drag matrix", is made of drag terms. In general all elements of the Fick matrix depend on the composition, not only the "off-diagonal terms".
- 2026-12-28: the opening did not say that the measurements are one of five sets of runs (Fig. 2 of Duncan and Toor). The ranking
  of the three scalar forms belongs to that set.
- 2026-12-28: the reuse advice left out three conditions: the pair diffusivities must be given at the reader's temperature and
  pressure, in a non-ideal liquid they depend on the composition, and `t_end` must be scaled with the cell. The docstring of
  `fick_matrix` did not say that it is for three species only.
- 2026-12-28: "near-constant and predictable" was said of the pair diffusivities in general. It holds for ideal gas mixtures.

- 2026-12-26: the comparison used the `A4.9` rows with two markers absent and two holding the mean of two merged
  markers; those four rows are corrected. The page now compares on 30 <!-- claim: n_exp_points --> points
  ("the `A4.9` dataset, 28") and 24 <!-- claim: n_paired_points --> of them after t = 0 ("Over the 22"). The mean
  deviations are 0.56 % <!-- claim: mean_abs_dev_ms --> for Maxwell–Stefan ("0.59 %"),
  3.04 % <!-- claim: mean_abs_dev_wilke --> for Wilke with CO₂ eliminated ("3.14 %"),
  1.43 % <!-- claim: mean_abs_dev_wilke_elim_n2 --> with N₂ eliminated ("1.44 %"),
  4.40 % <!-- claim: mean_abs_dev_wilke_elim_h2 --> with H₂ eliminated ("4.31 %") and
  1.22 % <!-- claim: mean_abs_dev_wilke_correction --> with a correction flux ("1.25 %"). After t = 0 they are
  0.70 % <!-- claim: mean_abs_dev_ms_after_t0 --> ("0.75 %") and 3.80 % <!-- claim: mean_abs_dev_wilke_after_t0 -->
  ("3.99 %"), and the paired difference is 3.10 % <!-- claim: mean_abs_dev_wilke_minus_ms --> ("3.25 %") with a standard
  error of 0.55 % <!-- claim: mean_abs_dev_wilke_minus_ms_se --> ("0.58 %").
- 2026-12-26: reuse advice "`length`, `vol_1`, `vol_2`, `LA_EFF` for another straight capillary". Only $(L/A)$ acts on
  the mole fractions; `length` alone changes only the capillary volume.
- 2026-12-26: "any `struct:S9` page can swap constitutive models this way". The closures serve a closed cell without a
  net flux; a Stefan tube (`A4.8`) has one.
- 2026-12-26: "`B1.11` multicomponent pellet" as a related page. The gallery has no such page; the entry is removed.
- 2026-12-23: "the scalar effective diffusivity fails structurally: osmotic diffusion, uphill
  diffusion, and the diffusion barrier", and one species "always has to be demoted". Only a
  species that carries a positive scalar diffusivity itself, without a net or correction
  flux, cannot show these. With nitrogen by difference or with a correction flux the same
  diffusivities give all three, with errors in the N₂ difference of
  3.4 % <!-- claim: n2_diff_err_wilke_elim_n2 --> and 2.7 % <!-- claim: n2_diff_err_wilke_correction --> (mole %).
- 2026-12-23: reuse advice for a different geometry was to change `nu`. That loses mass,
  because one area serves both bulb balances and the grid starts at the axis. Keep `nu = 0`
  and put the integral of dz/A(z) in `LA_EFF`.
- 2026-12-23: reuse advice "add Knudsen terms to $[B]$: the dusty gas model". With wall friction
  the n balances are independent and the fluxes are not reduced by one: see `A4.3`.
- 2026-12-23: the review's initial nitrogen flux was printed as confirmed. It is
  0.54 <!-- claim: review_j2_over_full --> of the full solve,
  1.785e-5 <!-- claim: j2_scaled_full --> m²/s for the flux times l/c_t; only the flux ratio is comparable.
- 2026-12-23: the course of nitrogen's effective diffusivity was presented as this page's
  computation of the review's Fig. 4 sketch. Fig. 4 plots the flux against the gradient;
  Duncan and Toor (p. 38) state the behaviour, and the review's Fig. 18 plots the flux and
  the difference against time.
- 2026-12-23: the digitisation error was given as the only yardstick for the deviations. Duncan
  and Toor expect a larger experimental error, 2.6 mole % (p. 41). The mean deviation of the Wilke law
  with nitrogen by difference, 1.43 % <!-- claim: mean_abs_dev_wilke_elim_n2 -->, lies inside it, but single
  points do not.
- 2026-12-23: reuse advice to judge a scalar diffusivity from the off-diagonal elements at the feed
  composition. These depend on the eliminated species: compare the fluxes.
- 2026-12-23: the review was said to list three situations in which a scalar diffusivity is
  legitimate. It lists four; flux ratios fixed by a heterogeneous reaction (eq. 35) was missing.
- 2026-12-23: the back-solve was said to return "the authors' unrounded diffusivities". It returns
  them within the rounding of the printed elements, which allows
  3.1 % <!-- claim: b12_backsolve_rounding_dev --> in `B12`; and "the matrices carry two significant
  figures", where most of [B] and [D] carry three.
- 2026-12-23: for more species the reuse advice did not name `n_i` and `n_ind`, and for a non-ideal
  mixture it did not give the order, which is [B]^-1 [Gamma].
- 2026-11-10: the N₂ difference "peaks +0.1227 at t = 7.52 h" was the largest step
  value of the march; extrapolated to zero step the N₂ flux vanishes at
  7.504 <!-- claim: n2_barrier_time_h --> h, where the difference is
  0.1231 <!-- claim: n2_barrier_dx -->.
- 2026-11-10: "D1_eff (H2) range        : 6.43e-5 ... 7.55e-5 m2/s - positive and finite throughout, straying at most 5.4%"
  divided each step's flux by the previous step's bulb gradient. With both at the
  same time and extrapolated to zero step, hydrogen's effective diffusivity is
  4.9 % <!-- claim: h2_eff_excursion --> below its lower pair value at the end of the
  run, where the excursion is still growing.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```
