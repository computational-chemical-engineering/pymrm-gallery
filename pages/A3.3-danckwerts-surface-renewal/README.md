# A3.3: Danckwerts surface renewal

**If the liquid at a gas-liquid surface is renewed at random, the absorption
coefficients of different gases in the same liquid and the same flow grow as the
square root of their diffusivity in that liquid, where a stagnant film of fixed
thickness makes them proportional to the diffusivity itself. That square root holds for
any distribution of surface ages, and also with a first-order reaction of the same rate
constant, as long as the liquid is deep and nothing else limits the uptake. A resistance in series, an
instantaneous reaction with a reagent that has its own diffusivity, or a liquid
layer too thin for the renewal gives another exponent. Danckwerts' paper contains no
measurement that could test the square root: his one estimate of the renewal rate
comes from absorption coefficients of a single gas in water, which a film of the
right thickness fits just as well.**

Replace the stagnant interfacial film with a surface that is continually torn up
and replaced, assume the chance of an element being replaced does not depend on
its age, and the age distribution is forced: `phi(theta) = s exp(-s theta)`.
Averaging the penetration flux over it gives `k_L = sqrt(Ds)`, against film
theory's `k_L ~ D`.

**Source.** P. V. Danckwerts, *Significance of liquid-film coefficients in gas
absorption*, Ind. Eng. Chem. **43**(6) 1460-1467 (1951),
[doi:10.1021/ie50498a055](https://doi.org/10.1021/ie50498a055). Read from the ACS
PDF at its **native 300 ppi** (`pdfimages -list`: CCITT-G4 bilevel, 300 ppi;
rendering higher is interpolation), with the two constants the text layer
mangles re-read on nearest-neighbour crops at that resolution. The PDF is not in
this repository.

## How it is solved

`Element` (`model.py`) is one surface element with an optional first-order
reaction: the diffusion operator from `construct_grad` and `construct_div`,
assembled once and kept in banded form, backward Euler on age steps uniform in
`sqrt(theta)` (one `solve_banded` call per step), Richardson-extrapolated in the
step. The surface flux comes from the discrete mass balance, with boundary fluxes
read by `compute_boundary_values`. `TwoSpeciesElement` solves the second-order
pair with one `newton` call per step and the analytic Jacobian of the source,
assembled with `construct_coefficient_matrix`; its results are extrapolated in
the step and in the grid. Refinement studies use `pymrm.checks.observed_orders`,
and the source Jacobian is checked with `pymrm.checks.check_jacobian`.

## What the page establishes

- **Six of the numbers the paper prints** reproduce, and three of them are loose
  enough to be worth stating rather than rounding away (the depth at 1 hour is
  6.83 <!-- claim: depth_1h_mm --> mm against his "about 6 mm").
- **The element against the closed forms**: eqs. 8, 10/30 and 12/34 with
  relative deviations -4.0e-5 <!-- claim: R_vs_eq8_rel -->,
  -1.6e-5 <!-- claim: R_vs_eq30_rel --> and -3.9e-5 <!-- claim: R_vs_eq34_rel -->,
  each being the grid error of 400 cells
  (3.9e-5 <!-- claim: space_err_n400 --> for eq. 8) plus the extrapolated step
  error. Orders from successive differences: 1.00 <!-- claim: time_order --> in
  the step, 2.00 <!-- claim: space_order --> in the grid.
- **A printed defect in eq. 25**, proved from the paper's own eqs. 9 and 29: the
  exponent needs `H^2`. With it, eq. 25 reproduces eq. 9 at every `(H, k_G/H)`
  swept to round-off; as printed it reproduces it nowhere (closest
  4.2 % <!-- claim: eq25_printed_best_dev_over_Hk --> off).
- **Where the exponent survives.** It is exactly one half for any age distribution, a
  patchwork of renewal rates and a first-order reaction. The eddy-diffusion
  resistance of eq. 6 lowers it to 0.25 <!-- claim: n_eq6_kE1 --> at
  `k_E = sqrt(Ds)`. In the instantaneous reaction of eqs. 15 and 16, with `D` varied
  at fixed `D'`, it is 0.351 <!-- claim: n_eq15_c0p1 -->,
  0.208 <!-- claim: n_eq15_c0p3 --> and 0.0848 <!-- claim: n_eq15_c0p10 --> at
  `c0'/c*` = 1, 3 and 10, at `D = D'`.
- **The case he says he could not solve**: the second-order reaction, solved
  directly, turns his 10 % bound into a measurement at `r'c0'/s = 1`. At his illustrative point
  the substitution is in error by
  +0.210 <!-- claim: so_err_at_printed_50_pct --> %; it reaches 10 % at
  c0'/c* = 0.856 <!-- claim: so_10pct_point_c0p_over_cstar -->, a factor
  62 <!-- claim: eq36_conservative_factor --> below the 53 that eq. 36 demands. DeCoursey's explicit approximation for the same
  model (1974, Eq. 21) gives +0.206 <!-- claim: dec21_err_at_50_pct --> % and
  0.823 <!-- claim: dec21_10pct_point -->; `F3.3` tests it against the exact model.
- **A second route to eqs. 15 and 16**: the same solver at r'c0'/s = 3000 lands
  within 0.48 <!-- claim: inst_vs_eq15_worst_pct --> % of eq. 15, a deviation
  that shrinks as the rate grows.
- **Film theory and surface renewal as two ends of one calculation**:
  `k_L = sqrt(Ds) coth(d sqrt(s/D))`, whose exponent `n = 1/2 + z/sinh 2z` runs
  from 1 to 1/2 as the layer deepens. This is the film-penetration model of Toor and
  Marchello (AIChE J. 4, 97-101, 1958, doi:10.1002/aic.690040118): the closed form is the
  sum of their series, Eq. 13a, and they state both limits of the exponent (p. 99). It is
  also the case of zero reaction rate of Eq. 6.4.3-1 in Froment, De Wilde and Bischoff
  (2011, p. 356), credited there to Huang and Kuo.
- **Why the sqrt(D) exponent cannot be tested from this paper**, stated as the
  page's main negative result.

## What it does not do

The paper has no data of its own. It quotes an apparent surface-resistance
coefficient for CO2 and water from Higbie (1935), about "0.05 cm. per second"; in
series with the liquid it would lower the exponent to
0.438 <!-- claim: n_eq10_kS_CO2_water --> at `D` = 1e-5 cm2/s and `s` = 5 per
second, if `k_S` does not depend on `D`. `s` comes from inverting the very relation
one would want to test. That is an inference, flagged as one: the paper writes
"calculated from published values of `k_L`" without the step, but it identifies
`sqrt(Ds)` with `k_L` (eqs. 5 and 8) and says that `s` "might be determined from
measurements of `k_L`" (p. 1463). So film theory and surface renewal fit that number
equally well, with zero residual each. Nothing here is validated
against a measurement. Whitman (`A3.1`) and Higbie (`A3.2`) are separate cases;
`A3.2` takes the three-way comparison this page declines. That does not touch
this paper's own finding: the `sqrt(D)` exponent is not testable from anything
Danckwerts prints.

## Corrections

- 2026-12-22: said "Every complication *inside* the liquid" "leaves
  $n = \tfrac12$ untouched", and in the index entry that the exponent "collapses only
  when a resistance sits in SERIES with the liquid". An instantaneous reaction with a
  reagent of fixed diffusivity (eqs. 15 and 16) also changes it, to
  0.208 <!-- claim: n_eq15_c0p3 --> at c0'/c* = 3 and `D = D'`, with `D` varied at fixed `D'`, and the eddy-diffusion resistance of
  eq. 6 is itself inside the liquid and gives 0.25 <!-- claim: n_eq6_kE1 --> at
  `k_E = sqrt(Ds)`. The text also called series resistance "the thing it does not dwell
  on"; the paper treats it at length.
- 2026-12-22: called `s` the paper's "one physical number". The paper also quotes an
  experimental one for the same gas and liquid, an apparent surface-resistance
  coefficient (p. 1463), which it credits to Higbie (1935); the index entry credited
  it to Danckwerts (1949).
- 2026-12-22: said "Every number the paper prints" reproduces. Six of its stated results
  are recomputed as printed; the threshold of eq. 36 comes out at
  53 <!-- claim: eq36_threshold_c0p_over_cstar --> against the printed 50, and two of the
  paper's error bounds are not recomputed.
- 2026-12-22: said "eq. 8 is the only relation" in the paper joining `s` and `k_L`. The
  paper also identifies `sqrt(Ds)` with `k_L` at eq. 5, joins the two in eq. 6, and says on
  p. 1463 that `s` might be determined from measurements of `k_L`.
- 2026-12-22: said that the error of the pseudo-first-order substitution and its 10 %
  point "have no second route". DeCoursey's explicit formula for the same model (1974,
  Eq. 21) is an approximate one: +0.206 <!-- claim: dec21_err_at_50_pct --> % at the
  paper's illustrative point, and the 10 % point at
  0.823 <!-- claim: dec21_10pct_point -->.
- 2026-10-31: gave the error of the pseudo-first-order substitution at
  c0'/c* = 50 as +0.22 %. That value was extrapolated in the step only, on 250
  cells, and carried the grid error (the known-answer case's
  +0.0104 <!-- claim: so_control_extrap_pct --> % after step
  extrapolation is that grid error, not step error). Extrapolated in both axes it
  is +0.210 <!-- claim: so_err_at_printed_50_pct --> %.
- 2026-10-31: said eq. 36 is conservative by a factor of 53 in the concentration
  ratio, with the exact 10 % point near 1. The 10 % point is
  c0'/c* = 0.856 <!-- claim: so_10pct_point_c0p_over_cstar -->, root-found, and
  the factor is 62 <!-- claim: eq36_conservative_factor --> against the threshold
  of 53 <!-- claim: eq36_threshold_c0p_over_cstar -->.
- 2026-10-31: said the substitution is accurate to better than 1 % over
  essentially the whole range where diffusion and reaction play roughly equal
  parts. At r'c0'/s = 1 it is 4.8 <!-- claim: so_err_at_c0p_2_pct --> % at c0'/c* = 2 and
  1.04 <!-- claim: so_err_at_c0p_10_pct --> % at 10; it is below 1 % from 25
  upward.
- 2026-10-31: said a Dirichlet base on the reacting element moves the rate by
  +3.8 % because the deep liquid must decay as c0 exp(-r theta). The +3.8 % came
  from reading the base outflow from the last cell centre, which is inconsistent
  with the operator's face gradient; read at the face, a Dirichlet base 45
  diffusion lengths down changes the rate by
  less than 1e-9 <!-- claim: dirichlet_base_shift_depth45 -->. It does matter on a shallow
  element: 3 diffusion lengths deep, the Dirichlet base changes the rate by
  -2.3e-3 <!-- claim: dirichlet_base_shift_depth3 --> against the no-flux base on
  the same grid.
- 2026-10-31: listed the agreement of the two flux readings (mass balance and
  boundary gradient) as a (conditionally) structural row that "cannot be broken",
  because backward Euler conserves mass. It is the conservation identity of the finite-volume scheme, its gap is
  the residual of the banded solve, and a cell-centre read or a balance without
  the reaction breaks it. The same inconsistent base read made the finite-layer
  comparison with coth z 4.7e-6; read at the face it is
  7.4e-6 <!-- claim: kL_coth_worst_rel -->, the grid and step error.
- 2026-10-31: listed "arithmetic instead of harmonic face mean" as a structural
  break row. With a uniform diffusivity it injects nothing; it is gone.
- 2026-12-27: the docstring of `Element` gave `depth` in units of `sqrt(D/s)`. It is a plain length in the unit
  of `D`; the default of `45` is 45 diffusion lengths only for `D = s`.
- 2026-12-27: the reuse advice offered `age_average` for any process that "runs for a random duration". It holds when
  the chance of ending does not depend on the age; eq. 19 is for other distributions. It also did not say that
  the absorption beyond the last age is left out without a warning.
- 2026-12-27: advised "Do not reuse $s$". The paper proposes that use, for the same packing, flow rate and
  kind of liquid (p. 1461).
- 2026-12-27: the opening did not say that the square root compares gases in the same liquid and the same flow.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        Element, TwoSpeciesElement, age_average, rate, rate_second_order,
                eq15, lam_eq16, e21_decoursey
test_model.py   fast checks of model.py and two stored claims
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
data/           the paper's printed numbers and the experimental k_S it quotes, each
                with a provenance sidecar
```

Runtime about 200 s. No other page's dataset is loaded.
