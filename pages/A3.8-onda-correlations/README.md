# A3.8: The Onda correlations, and which of their fourteen constants a column design can feel

Onda, K., Takeuchi, H. & Okumoto, Y., *"Mass transfer coefficients between gas
and liquid phases in packed columns"*, **Journal of Chemical Engineering of
Japan** **1**(1) 56-62 (1968),
[doi:10.1252/jcej.1.56](https://doi.org/10.1252/jcej.1.56).

Onda, Takeuchi and Okumoto (1968) give the wetted area and the liquid-side and
gas-side mass transfer coefficients of a packed column in three correlations.
**In the page's absorber (air and water on 1-in spheres, a soluble solute with
three quarters of the resistance in the gas), and with each printed constant made
1 % larger, the exponent of the gas-side Reynolds number moves the height most:
0.707 in place of 0.7 shortens the column by 2.8 % <!-- claim: largest_1pct_reldev -->.** With a solute five times less soluble, the exponent of the
liquid-side Schmidt number moves it most. Doubling the exponent of the gas-side
Schmidt number moves the height by only 0.73 % <!-- claim: e_ScG_doubled_reldev --> here, because that number is near 1
for this gas. Whatever the prefactors, the exponents also cap the slope of
$\ln(k_L a)$ against $\ln L$ at 0.8 <!-- claim: window_hi -->, and two of the six slopes in the authors'
Table 1 lie above that cap.

- **Structures:** `S3` (1-D steady BVP)
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`OndaSet`, the counter-current `Absorber` and its closed form),
  tested by `test_model.py`. The paper's algebra, the studies and the break table
  stay in the notebook.
- **Data:** three CSVs in `data/`, each with a `.meta.yaml` sidecar: the fourteen
  printed constants of eqs. (1) to (3) and the four of eqs. (4) and (5), Table 1
  (page 57), and the scalar results printed in the text. Every value is a printed
  numeral read from 300 ppi renders, each equation and table row cropped to one
  line; thirteen of the fourteen were read twice, from the article and from the
  reprint in the companion article that starts on page 62 (it has no 2.00). Nothing is digitised.
- **Runtime:** about 9 s.

The article was identified by reading it: journal page 56 carries the title, the
byline and *"Received on July 10, 1967"*, the running feet read *"VOL.1 NO.1
1968"*, and CrossRef returns the same title, authors, volume, issue and pages for
`10.1252/jcej.1.56`.

## What the page shows

1. **Eq. (4) is eq. (3) rearranged, and recovering it checks the four
   gas-side constants together:** the exponent tests 0.7, the missing Schmidt number
   tests 1/3, and the prefactor tests 5.23 and -2.0 as one product. A `sympy`
   reduction and a numerical evaluate-and-regress over random property combinations both give a prefactor of
   0.774443 <!-- claim: jd_prefactor_symbolic --> against the printed `0.771`,
   +0.447 <!-- claim: jd_prefactor_dev_pct --> %, and the exponent `-0.30` with a
   gap below 1e-12 <!-- claim: jd_exponent_dev -->. The Schmidt number cancels
   exactly. The gap is inside the printed
   precision of `a_t D_p = 3.4`: 3.4076 <!-- claim: jd_atDp_for_printed_0771 -->
   reproduces `0.771` exactly.
2. **A ceiling the correlation cannot exceed, which Onda's own table breaks.**
   Eqs. (1) and (2) force `dln(k_L a)/dlnL` into (2/3, 0.8 <!-- claim: window_hi -->]
   for any packing, liquid and flow rate; the bound holds no prefactor, so
   refitting 1.45 or 0.0051 does not move it; refitting the
   exponents would. Of the six exponents of Table 1, 2 <!-- claim: table1_n_above_ceiling -->
   (both spheres) sit above the ceiling, the worst by
   0.06 <!-- claim: table1_worst_excess -->, each at least six half-units of the
   printed `n` from an edge.
3. **Which constants a design can feel.** Placed in a pymrm counter-current
   absorber, the elasticity of the packed height to thirteen constants is computed
   two ways, for the three prefactors also through the column solve. Eq. (1)'s `0.75`
   is exactly inert wherever the packing and the liquid share a surface tension
   (change below 1e-14 <!-- claim: inert_075_reldev --> for a tenfold exponent), and
   doubling it moves the height by 7.8 % <!-- claim: e_sigma_doubled_reldev --> at
   `sigma_c/sigma = 0.85`. Eq. (3)'s `1/3` counts as far as the gas Schmidt number
   differs from 1. Doubled, it moves the height by
   0.73 % <!-- claim: e_ScG_doubled_reldev --> for the page's gas (`Sc_G` = 0.971), by
   +12.7 % <!-- claim: e_ScG_doubled_dev_Sc06 --> at `Sc_G` = 0.6 and by
   -14.6 % <!-- claim: e_ScG_doubled_dev_Sc18 --> at `Sc_G` = 1.8, with everything else
   the same.

## Agreement

| Check | Result |
|---|---|
| eq. (4) prefactor from eq. (3), two routes | 0.774443 <!-- claim: jd_prefactor_numeric --> numerically; routes agree below 1e-12 <!-- claim: jd_two_routes_spread --> |
| eq. (4) against Shulman's eq. (5) over `100 < X < 10,000` | -14.95 <!-- claim: eq45_dev_at_X100_pct --> % to +12.12 <!-- claim: eq45_dev_at_X10000_pct --> %, crossing at X = 1486 <!-- claim: eq45_crossover_X -->, mean over ln X 6.96 <!-- claim: eq45_mean_dev_pct --> % |
| window, analytic against numerical differentiation | below 1e-8 <!-- claim: n_window_two_routes --> |
| Table 1 inside the window | 4 <!-- claim: table1_n_inside --> of six rows |
| mean error in `n`: ceiling, no-coupling null, fitted constant | 0.0667 <!-- claim: mae_window_ceiling -->, 0.0967 <!-- claim: mae_null_no_area_coupling -->, 0.0533 <!-- claim: mae_null_fitted_constant -->; paired t 0.80 <!-- claim: t_ceiling_vs_no_coupling --> and 0.60 <!-- claim: t_fitted_vs_ceiling -->: six rows separate none of these point predictors, while every exponent exceeds 2/3 (t = 3.50 <!-- claim: t_n_above_no_coupling -->) |
| elasticities: chain rule against differences on `Z`, and through the column | below 1e-6 <!-- claim: elasticity_two_routes --> and below 1e-5 <!-- claim: elasticity_column_route --> |
| pymrm column against its closed form, 800 cells | 1.90e-6 <!-- claim: col_raw_reldev -->; orders 1.930 <!-- claim: col_order_face_min --> to 1.990 <!-- claim: col_order_face_max --> on 25 to 800 cells; Richardson limit below 1e-7 <!-- claim: col_richardson_reldev --> |
| the same outlet read at the last cell centre | 7.29e-4 <!-- claim: col_cell_centre_reldev -->, order 1.020 <!-- claim: col_order_cell_finest --> on the finest triple, falling toward 1 from above, solute balance off by 6.1e-4 <!-- claim: col_cell_imbalance --> (face values: below 1e-13 <!-- claim: col_imbalance -->) |

Deviations are `(computed - printed)/printed`.

## What pymrm adds

Eq. (6) as a boundary value problem instead of a quadrature: two counter-current
convective fluxes with velocity `[[G_M, -L_M]]`, a per-cell linear coupling and
outlet values read at the faces. With upwind faces the problem is linear and takes
one sparse solve; van Leer faces make it nonlinear, and `newton` on the exact
Jacobian of `ConvFluxTVD` solves it. On this page that buys a third route to the
elasticities of packed height to the three prefactors, through the solved column. It adds no accuracy:
the closed form of the same problem is exact. The correlations, the eq. (4)
identity and the exponent window are `sympy` and `numpy` and owe pymrm nothing.

## What this page does NOT do

- **Table 1 is compared through its exponents only.** The paper draws eq. (2) through
  the water data of Fig. 1 and eq. (3) through the absorption data of Fig. 3. It then
  compares them with other data: organic solvents, Table 1 included (Fig. 2, page 57),
  vaporization (Fig. 7) and distillation heights (Fig. 8, page 61). It does not say
  that those data were used in the fit. Those figures are not digitised here.
- **No test of `a = a_w`.** The article assumes it. The companion article that starts on
  page 62 announces a test with pseudo-first-order absorption data; only its first
  page was read here.
- **No comparison with A3.9 (Billet-Schultes) or A3.10 (Rocha-Bravo-Fair).**
- **The illustrative absorber is not Onda's.** Air and water at 25 °C are
  standard-table properties; the two diffusivities and `m = 1` stand for a soluble solute that is not named; `sigma_c/sigma = 0.85` and the `95 %` duty are
  page choices. The geometry, `a_t D_p = 6(1-eps) = 3.4` for spheres (page 58), is
  the only one the article supplies.

## Corrections

- 2026-11-09: said "The *outflow face* stays first order". The outlet face value
  from `compute_boundary_values` converges at orders
  1.930 <!-- claim: col_order_face_min --> to 1.990 <!-- claim: col_order_face_max -->
  on 25 to 800 cells; the first-order reading is the last cell centre.
- 2026-11-09: said "finds $L_M/(mG_M) = 1$ as the boundary where a counter-current column
  stops existing; eq. (6)'s integrand diverges there, which is harder to read
  than a solve that stops converging". The column solve converges for every `m` (at
  `m = 1.1 L_M/G_M` and the design height, `y_out/y_in` =
  0.4449 <!-- claim: y_out_beyond_pinch_over_y_in -->). What stops existing is a height
  that meets the duty, beyond `m` = 6.769 <!-- claim: m_duty_limit -->, where
  `L_M/(mG_M)` equals the removal; at `m = 1.1 L_M/G_M` the root search finds
  0 <!-- claim: duty_heights_beyond_pinch --> heights.

- 2026-12-23: said eqs. (2) and (3) were fitted to the data any comparison here would
  use, Table 1's runs included, and that Shulman's correlation is the paper's only
  comparison with data the authors did not fit. Page 57 draws eq. (2) through the water
  data of Fig. 1 and then compares the organic-solvent runs, Table 1 included, with it;
  vaporization and distillation data (Figs. 7 and 8) are further comparisons.
- 2026-12-23: said Norman's exponent must be 1.09, reading 0.61 as a ratio. The sentence
  on page 57 lists exponents close to 2/3, so 0.61 is read as Norman's exponent; the
  1963 original was not read.
- 2026-12-23: said no design calculation can see eq. (3)'s `1/3`. That holds near
  `Sc_G` = 1 only; at 0.6 and 1.8 doubling it moves the height by more than 10 %.
- 2026-12-23: advised the prefactor 2.00 for Raschig rings below 15 mm and Berl saddles
  below 1/2 in. The lower group of Fig. 3 includes 15 mm rings and 1/2-in saddles, and
  the text of the paper gives two different limits for saddles (pages 58 and 61).
- 2026-12-23: said all fourteen constants were read from two printings. The companion
  article prints thirteen of them; 2.00 is in this article only.
- 2026-12-23: the page description said the wetted area feeds the other two correlations
  and that the cap 0.8 is on the measured slope. The area feeds the liquid side only,
  and the cap is on the predicted slope.
- 2026-12-23: said the paper assigns 2.00 to 1/2-in spheres (it suggests that for
  vaporization only), that no refit moves the cap 0.8 (refitting the exponents does), that
  nothing in the article separates the area from the coefficient (eq. (1) gives the area
  alone), and that ref. 18 holds the critical surface tensions (it was not read).
- 2026-12-25: the figure title said "only eq. (3) matters" for a gas-film-controlled
  duty. Eq. (1) gives the area that multiplies `k_G`, so eqs. (1) and (3) matter
  there; eq. (2) is the one that drops out.
- 2026-12-25: said the two numbers `f_G` and `phi` "can be re-scaled to any other
  case". That holds for the elasticities of the three prefactors. An elasticity of an
  exponent also holds the logarithm of its own group, which changes with the loadings,
  the packing and the fluids.
- 2026-12-25: said the agreement of the column route is limited by "the column's own
  discretisation error at n = 400". The gap is the same with other cell counts and with
  the closed form in place of the column; it comes from the step of the central
  difference.
- 2026-12-25: said the elasticity check "fails if either the derivation or `OndaSet` is
  wrong". It fails for a wrong group or the wrong area in `OndaSet`, but not for a wrong
  value of a constant: both routes use the same values.
- 2026-12-25: said a molar velocity "would move it by a molecular weight, a factor of
  about 29 for air". The usual molar form of `j_D` is the same quantity and gives the
  same number; a factor of that size comes only from mixing kg and kg-mole.
- 2026-12-25: said an exponent "counts most of the printed constants" without a scale.
  The ranking holds when each printed constant is made one percent larger. Per unit of
  exponent the page's own table ranks the Froude exponent first.
- 2026-12-25: said a constant `j_D` is off by about 100 % at each end of the range. Set
  at X = 1000 it is 50 % too low at X = 100 and 100 % too high at X = 10000.
- 2026-12-25: called the rounding of the printed 3.4 the "likeliest source" of the gap
  between 0.7744 and 0.771. The page shows only that this rounding covers the gap.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: the three datasets are committed CSVs in `data/`.
