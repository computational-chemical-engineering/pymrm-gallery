# G1.8: Trickle-bed reactor with partial catalyst wetting

Herskowitz, M. and Smith, J. M. (1983). *Trickle-bed reactors: a review.*
AIChE Journal **29**(1) 1–18. doi:10.1002/aic.690290102

In a trickle bed, a partly dry catalyst pellet can work better than a fully wetted
one, when the gas brings the reactant to the dry part more easily than the liquid
brings it to the wetted part. Figure 6 of Herskowitz and Smith (1983) is a
calculation, not a measurement, of how much better, with the gas-side resistance
taken as negligible. **From the second row down, the legend of that figure and its
drawn curves disagree by one row: the paper's own equations give the first three
curves, counted from the top, at the liquid rates 0.50, 2.0 and 7.0 kg/(m² s), the first, third and fourth
values of the legend.** At a Thiele modulus of 10 they then meet the curves within
the reading error of about 7 <!-- claim: chi_reading_error_worst_pct --> % with nothing fitted, while with the legend as printed they give about
four <!-- claim: chi10_dev_printed_curve3_pct --> times the value of the third curve. The fourth curve fits a rate of about 10, read back from the curve itself, and
the figure cannot show whether the legend or the plotting is wrong.

- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`
  (`Closures` for Eqs. 20 and 21, the Table 1 closed form, the root finders
  `reconstruct_L` and `alpha_gs_for`, and the pymrm pellet `WettedSphere`),
  tested by `test_model.py`.
- **Runtime:** about seven seconds.
- **Data:** `data/herskowitz-smith-1983-fig6.csv`, one straight line per drawn curve
  (tier 6: the authors' own calculation). The page uses its position at $\phi = 10$
  only. The data file reduces each drawn curve to a straight line, and the printed grid
  is slightly rotated in the scan, so the slopes of the fitted lines are not used.

## The result

| drawn curve | legend | deviation as printed | $L_m$ read back | deviation, legend moved one row |
|---|---|---|---|---|
| 1 | 0.50 | +1.0 <!-- claim: chi10_dev_printed_curve1_pct --> % | 0.508 <!-- claim: L_rec_curve1 --> | +1.0 <!-- claim: chi10_dev_shifted_curve1_pct --> % at 0.50 |
| 2 | 1.0 | +69 <!-- claim: chi10_dev_printed_curve2_pct --> % | 2.046 <!-- claim: L_rec_curve2 --> | +1.9 <!-- claim: chi10_dev_shifted_curve2_pct --> % at 2.0 |
| 3 | 2.0 | +314 <!-- claim: chi10_dev_printed_curve3_pct --> % | 7.061 <!-- claim: L_rec_curve3 --> | +1.6 <!-- claim: chi10_dev_shifted_curve3_pct --> % at 7.0 |
| 4 | 7.0 | +152 <!-- claim: chi10_dev_printed_curve4_pct --> % | 10.18 <!-- claim: L_rec_curve4 --> | +6.4 <!-- claim: chi10_dev_shifted_curve4_pct --> % at 10, a rounded value |

Deviation is (model − figure)/figure at $\phi = 10$. The reading of the figure
resolves $L_m$ to 11 <!-- claim: L_rec_tol_curve1_pct -->,
8 <!-- claim: L_rec_tol_curve2_pct --> and 4 <!-- claim: L_rec_tol_curve3_pct --> %
for the first three curves.

A different correlation could have the shape the printed legend asks for, so the
spacing of the curves alone does not exclude it. The figure and the paper do. With the
$f_e$ printed beside each $L_m$, which is that of Eq. 20, the printed legend needs
$\alpha_{gLs}$ = 0.72 <!-- claim: alt_c_alpha_gLs_curve1 -->, 1.54 <!-- claim: alt_c_alpha_gLs_curve2 -->,
4.64 <!-- claim: alt_c_alpha_gLs_curve3 --> and 4.06 <!-- claim: alt_c_alpha_gLs_curve4 -->: three times larger
at $L_m$ = 2.0 than at 1.0, and not larger at 7.0. With Eqs. 20 and 21 as printed the second and
third curves fall on the $L_m$ of the third and fourth legend rows.

Page 8 also cites "Table 2" for the solution for the sphere; it is in Table 1, page 4.

## Validation

Every check is followed by a deliberate break; the notebook's defect-injection table
lists every row.

- Eq. 20 against the $f_e$ printed inside the figure: within
  0.005 <!-- claim: eq20_max_abs_err_vs_printed -->.
- The pymrm finite-volume pellet against Table 1's sphere row: within
  3.1e-4 <!-- claim: pymrm_vs_table1_maxdev --> for $\phi$ from 1.07 to 45.5. The scheme
  is second order (2.00 <!-- claim: grid_order_finest_phi2 --> at $\phi = 2$).
- The reconstruction is only as sharp as the reading of the figure:
  4 <!-- claim: recon_check_n_unrejected --> injected defects of Eq. 21's second term
  stay below its tightest bar, because the first term carries
  87 % <!-- claim: eq21_first_term_resistance_share_at_Lm1 --> of the resistance at
  $L_m = 1$.
- The reconstruction needs a large gas-solid Biot number, not an infinite one: at 300
  the three printed values return within
  4.0 <!-- claim: L_rec_alpha_gs_300_worst_pct --> %.
- The Eq. 6 superposition is used, not tested. The paper reports the test (page 5):
  less than 10 % discrepancy with exact solutions over a wide range of parameters; its Figure 4,
  for a slab, reads about 14 % at $\phi$ = 11, $\alpha_{gLs}$ = 1 and $\alpha_{gs}$ = 10⁴.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/G1.8-trickle-bed-partial-wetting/index.py   # after editing index.py
python scripts/run_kernels.py pages/G1.8-trickle-bed-partial-wetting
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/G1.8-trickle-bed-partial-wetting/test_model.py
```

## Corrections

- 2026-10-30: stated that the observed grid order rises from 2.1 to 2.8 as the
  surface layer resolves, consistent with a second-order scheme whose coarse-grid
  error is dominated by the boundary layer. The observed rate at $\phi = 45.5$
  rises from 2.13 <!-- claim: grid_order_coarsest_phimax --> to a plateau of
  2.84 <!-- claim: grid_order --> ($n_u$ = 400 to 1600) and then falls on finer
  grids, to 2.66 <!-- claim: grid_order_finest_phimax --> between $n_u$ = 3200
  and 6400; at $\phi = 2$ the order is 2.00 <!-- claim: grid_order_finest_phi2 -->.
  The scheme is second order; the 2.8 is a pre-asymptotic rate.
- 2026-10-30: stated that the Newton residual is reported next to every solve
  and guards against a non-converged solve. It was printed for one solve, and no
  solve checked convergence; every solve now raises when `newton` does not
  converge (all converged).
- 2026-10-30: the Reuse table said `WettedSphere(nu=0)` gives the slab and
  `nu=1` the cylinder. With the sphere's length ratio 3 they miss Table 1's slab
  and cylinder rows by tens of per cent; with `n_scale` 1 and 2 they agree to
  1.1e-5 <!-- claim: reuse_slab_vs_table1 --> and
  9.6e-5 <!-- claim: reuse_cylinder_vs_table1 -->. It also called the fully
  wetted pellet `B1.1`; `B1.1` is its $\alpha \to \infty$ (Dirichlet) member.
- 2026-10-30: the data sidecar gave Eq. 20 at $L_m = 7$ as 0.936; it is 0.935.
  It also listed the re-digitisation's smallest refit gap as a measurement; it
  is a derived model result and is now labelled so.
- 2026-12-23: reported that the drawn curves are steeper than the model (log–log slope
  1.111 against 1.077), with a solid sign and no explanation. That comparison used the
  slopes of straight lines fitted to curves that are bent, read on rectangular axes while
  the printed grid is rotated in the scan; the slopes, and the deviations away from
  $\phi = 10$ that rested on them, are not used.
- 2026-12-23: stated that no reparameterisation can rescue the printed legend. A
  different wetting correlation can, but the figure prints the $f_e$ of
  Eq. 20 beside each $L_m$, and a different Eq. 21 would have to triple $\alpha_{gLs}$ from
  $L_m$ = 1.0 to 2.0 and not raise it from 2.0 to 7.0.
- 2026-12-23: stated that for reaction orders other than one the gain has no closed form
  and that this page adds the case. The paper prints the superposition for any order
  (Eq. 7) and credits Goto et al. (1981) with a numerical and an explicit approximate
  solution.
- 2026-12-23: `C_star_L` on `chi` was advised for a liquid below saturation, but the code
  divided by the wetted pellet at $C^*_L = 1$. Eq. 19 divides by the wetted pellet at the
  same $C^*_L$; at $L_m = 2$, $\phi = 10$ and $C^*_L = 0.5$ the gain is
  3.11 <!-- claim: chi_half_saturation -->, not 1.06. No number of Figure 6 is affected.
- 2026-12-23: the catalogue said that with the legend corrected all four curves close with
  nothing fitted. That holds for three; the fourth $L_m$ is read back from the curve.
- 2026-12-23: the Reuse table offered `m=...` for any reaction order. It works for $m$ of 1
  or more; for $m$ = 0.5 the solver stops with an error from $\phi$ of about 1.2.
- 2026-12-23: the notebook placed the largest observed grid order at $\phi = 45.5$ between
  $n_u$ = 200 and 400; it is between 400 and 800.
- 2026-12-23: stated that Table 2 of the paper holds the pressure-drop constants. It holds
  the constants of Eq. 10, the correlations for the gas-liquid mass transfer coefficient and
  the interfacial area (page 5).
- 2026-12-23: called the legend misaligned and the reconstruction conditional on an infinite
  $\alpha_{gs}$. The figure cannot show whether the legend or the plotting is wrong, and at
  $\alpha_{gs}$ = 300 the three printed values still return within
  4.0 <!-- claim: L_rec_alpha_gs_300_worst_pct --> %.
- 2026-12-26: the `n_scale` docstring of `WettedSphere` named 3 as the one value that is
  not a defect, which is wrong for the slab and the cylinder. The value that matches the geometry is `nu + 1`: 1 for the
  slab, 2 for the cylinder, 3 for the sphere.
- 2026-12-26: the Reuse section called `B1.4` "the observable form of the same Thiele
  modulus". `B1.1` and `B1.4` define the modulus on the radius: for the sphere
  it is $3\phi$ of this page, and the $\Phi$ of `B1.4` is $9\,\eta_o\,\phi^2$ when its
  $c_0$ is the $C_L$ that scales the concentrations here.
- 2026-12-26: `chi` and `chi_table1` returned a number at every $L_m$. Above the
  $L_m$ where Eq. 20 gives $f_e = 1$ the dry fraction is negative and the number has no
  meaning; both functions raise a `ValueError` there. The paper asks for a measured
  wetting efficiency at low $L_m$ and $\phi \gg 1$ (page 8); the Reuse section says so.
- 2026-12-26: the Reuse section said "the reference is the fully wetted pellet in the same
  liquid, as in Eq. 19". The reference is a pellet with $f_e = 1$ and the same
  $\alpha_{gLs}$; a fully wetted bed has a different $\alpha_{gLs}$, because Eq. 21 contains
  the $f_e$ of Eq. 20.
- 2026-12-26: the Reuse section gave the slab and cylinder as `nu` and `n_scale` only. `chi`
  of those objects still takes $\alpha_{gLs}$ from Eq. 21, which is for the spheres of Figure 6;
  pass `closures=` for the shape.
- 2026-12-26: the opening said the legend as printed "misses the third curve by
  314 %". The reading of the curve at $\phi = 10$ carries an error of several per cent, so the
  opening says about four times the value of the third curve; the table keeps the
  deviation from the data file.
- 2026-12-26: the description said "legend and curves are one row apart". The first row
  agrees; the disagreement is from the second row down.
- 2026-12-26: the data section said a straight line through a curve of the model's shape
  "lies about 3 % below it, inside that error". Read against the printed gridlines the
  data-file values at $\phi = 10$ lie further below the drawn curves; the sentence is removed.
