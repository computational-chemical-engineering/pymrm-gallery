# A2.3: Taylor–Aris dispersion

**A slug of solute in laminar tube flow ends up spreading as if by diffusion, but
the variance of the slug takes much longer to follow that law than its growth rate
suggests. At a centreline Peclet number of 50, for a slug released evenly over the
cross-section, the variance grows at 95 % or more of its final, constant rate (Taylor's) from
`τ = tD/a²` = 0.20 <!-- claim: tau_settle_5pct_modal --> on, with `a` the tube radius and
`D` the molecular diffusivity. The variance itself,
which is what a lumped dispersion coefficient predicts, is then still 30 % <!-- claim: variance_short_at_rate_5pct_modal -->
short, and comes within 5 % only
from `τ` = 1.24 <!-- claim: tau_variance_5pct_modal -->, 18.2 <!-- claim: variance_5pct_equilibration_times -->
radial equilibration times or 31.0 <!-- claim: tube_length_variance_5pct -->
tube radii of travel. At this Peclet
number or a higher one, a lumped axial dispersion coefficient applied from the inlet of a
laminar tube therefore needs a residence time of tens of equilibration times to predict
the variance within a few per cent.**

At high Peclet number the dispersion coefficient is far larger than the molecular
diffusivity, and it gets *smaller* as the solute diffuses faster.

- **Structures:** `S3` (1-D steady BVP), `S6` (2-D PDE)
- **Reference:** Taylor (1953), Proc. R. Soc. Lond. A 219(1137) 186–203,
  doi:10.1098/rspa.1953.0139. The sum `D + k` is Aris's (1956, Proc. R. Soc. Lond. A
  235, 67–77), as given by Levenspiel (1999, *Chemical Reaction Engineering*, 3rd ed.,
  Fig. 15.2); the transient modal series is Barton's (1983, J. Fluid Mech. 126,
  205–218), as given by Vedel & Bruus (2012, J. Fluid Mech. 691, 95–122,
  doi:10.1017/jfm.2011.444)
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`closure`, the homogenisation closure; `Slug` and `run_history`,
  the 2-D transient with per-step moments and settling roots), tested by
  `test_model.py`. Taylor's closed forms and the modal series stay in the
  notebook.
- **Runtime:** about 210 s.

## Agreement

Two independent routes to Taylor's Eq. 25, `k = a²u₀²/(192 D)`; the 2-D route is compared
with `D + k`:

| Route | Result |
|---|---|
| homogenisation closure (1-D, no convection), grid mean subtracted | 1.9e-9 <!-- claim: closure_rel_err_n200 --> relative at `n_r = 200`, observed order 4 |
| the same closure over Pe = 2 to 398 | an identity: `k ∝ Pe²` exactly, so the relative error is the grid error, `-3/n_r⁴`, at every Pe |
| direct 2-D transient, window τ = 0.6 to 1.2 | 1.112 % <!-- claim: direct_late_rel_err_n3200 --> at `n_z = 3200`, first order in Δz, extrapolated limit -2.4e-5 <!-- claim: direct_late_richardson_rel_err --> |
| the same, window τ = 0.2 to 1.0 | extrapolated limit 0.416 % <!-- claim: direct_richardson_rel_err --> below Eq. 25: the start-up deficit, 0.407 % <!-- claim: modal_window_deficit_early --> by the modal series |

Against the paper: Taylor's worked capillary run recomputes to 0.04 % <!-- claim: taylor_k_rel_err -->
in `k` and 0.38 % <!-- claim: taylor_D_rel_err -->
in the diffusivity it implies, 5.98e-6 <!-- claim: taylor_D_inferred --> cm²/s. Two
further runs in the same 0.0252 cm tube give 7.85e-6 <!-- claim: taylor_D_eq42 -->
(Eq. 42, printed "0.79 × 10⁻⁵") and 8.02e-6 <!-- claim: taylor_D_eq43 --> (Eq. 43, printed
"0.80 × 10⁻⁵"). All three lie inside the range "0.435 × 10⁻⁵ to 1.5 × 10⁻⁵" that Furth &
Ullmann measured between 0.01 g/ml and infinite dilution. That range is the
concentration dependence of `D`, not a scatter, so this alone is a loose test.

## Watch the velocity convention

`u₀` is the **centreline** velocity, as in Taylor's paper. The mean is `u₀/2`,
so the equivalent form is `k = a²ū²/(48 D)`. Using the mean velocity with 192
gives an answer four times too small.

## What the page adds

Taylor states when his result applies as an inequality: a time of flow long compared
with the radial equilibration time `a²/(3.83²D)`. The page evaluates the known transient
series of the closure and checks it with the 2-D simulation. It answers two different
questions, for a slug released evenly over the cross-section at Pe = 50:

| band | the growth rate only: within the band from τ | the variance itself: within the band from τ |
|---|---|---|
| ±10 % | 0.1498 <!-- claim: tau_settle_10pct_modal --> | 0.619 <!-- claim: tau_variance_10pct_modal --> |
| ±5 % | 0.1970 <!-- claim: tau_settle_5pct_modal --> | 1.238 <!-- claim: tau_variance_5pct_modal --> |
| ±3 % | 0.2318 <!-- claim: tau_settle_3pct_modal --> | 2.064 <!-- claim: tau_variance_3pct_modal --> |
| ±2 % | 0.2594 <!-- claim: tau_settle_2pct_modal --> | 3.096 <!-- claim: tau_variance_2pct_modal --> |
| ±1 % | 0.3066 <!-- claim: tau_settle_1pct_modal --> | 6.191 <!-- claim: tau_variance_1pct_modal --> |

The variance keeps the start-up deficit: its shortfall fades only as
`k/(D + k)/(15 τ)`. At high Peclet number a band `b` needs a tube of about `Pe/(30 b)`
radii. The simulation, extrapolated in Δz, gives 0.620 <!-- claim: tau_variance_10pct_sim -->
for the ±10 % variance time; the tighter
variance bands rest on the series.

The rate times are close to `ln(A/b)/3.83²` with `A` = 0.9014 <!-- claim: modal_amplitude --> at
Pe = 50: each factor e of accuracy costs one equilibration time. The 2-D pymrm
simulation reproduces the rate times once its upwind numerical-dispersion floor (1.114 % <!-- claim: numerical_dispersion_floor_n3200 -->
of the rate at `n_z = 3200`,
equal to its closed form `Pe Δz/8 / (1 + Pe²/192)` to the radial error of the
24-cell grid) is removed: the corrected times lie 0.58 % <!-- claim: tau_settle_3pct_corrected_vs_modal -->
above the series in every band,
the bias of backward Euler and the radial grid in the fitted decay rate. Read off
a single mesh the same times are biased low (0.2115 <!-- claim: tau_settle_3pct_n3200 -->
for ±3 % at `n_z = 3200`), and a band
narrower than the floor is crossed and left again.

The series is scipy, not pymrm; pymrm supplies the operators of the closure and
the 2-D transient (`construct_grad`, `construct_div`, `construct_convflux_upwind`).

## Honest limits

Data tier 2, and the comparison is indirect: Taylor's raw concentration profiles
are not transcribed, only his worked inferences and the independently measured
range they are checked against. `D` changes with concentration over the runs, and the
model takes it constant.

The slug is only nearly symmetric: its skewness is 0.28 <!-- claim: skewness_tau0.2 -->
at τ = 0.2 and 0.20 <!-- claim: skewness_tau1 --> at τ = 1, and it
fades only slowly, as `τ^(-1/2)` at long times.

The direct simulation uses first-order upwind; its numerical dispersion is
measured, checked against a closed form and removed from the settling times by a
correction, not by the scheme. The settling times hold for a slug released
uniformly across the section at Pe = 50. Every claim on the page has a row in
the defect-injection table that fails its own check, except one labelled
structural: the spread of the closure's relative error across Pe, zero by
construction because the closure is linear in the velocity.

The 2-D domain is closed: no diffusive flux and a face velocity of zero on the
two end faces, so the volume-weighted operator's column sums are zero to
round-off and mass is conserved for any state.

## Reproduce

```bash
cd pages/A2.3-taylor-aris-dispersion
jupytext --sync index.py      # index.py is the source; index.ipynb is paired with it
jupyter nbconvert --to notebook --execute --inplace index.ipynb
GALLERY_OFFLINE=1 python -m pytest -q test_model.py
```

No PDF needed: the dataset is a committed CSV.

## Corrections

- 2026-08-05: the settling times were stated from one unrefined mesh
  (`n_z = 1600`), with the ±3 % threshold at τ = 0.1950 and the ±2 % band
  "never settling". Both were the mesh's numerical-dispersion floor: the ±2 %
  band is entered, and the thresholds are higher (see the table above).
- 2026-08-05: the Reuse section said `τ ≳ 1` where the page's result, for the growth
  rate only, was `τ ≳ 0.2`. The variance does need `τ ≳ 1`: see the first entry of
  2026-12-22.
- 2026-10-31: stated that the closure reproduces Eq. 25 to 1.0e-4 at
  `n_r = 200`, converging at second order, and that its singular system can be
  pinned at any cell. The exact mean `u₀/2` was subtracted, whose average on the
  grid is not zero, so the system was inconsistent: moving the pinned cell from
  the axis to the wall changes `k` by 1.5e-4 <!-- claim: closure_u0half_pin_gap_n200 -->,
  and the second-order error is that inconsistency. With the grid's own mean
  subtracted the pin changes `k` by round-off and the error is 1.9e-9 <!-- claim: closure_rel_err_n200 -->,
  at fourth order.
- 2026-10-31: stated that the direct simulation converges to Eq. 25 at first
  order in Δz and that its error is upwind numerical dispersion. Over the window
  τ = 0.2 to 1.0 it measured, it converges to 0.416 % <!-- claim: direct_richardson_rel_err -->
  below Eq. 25, the start-up deficit
  inside that window; over τ = 0.6 to 1.2 the limit is -2.4e-5 <!-- claim: direct_late_richardson_rel_err -->.
- 2026-10-31: stated that a wrong geometry (`nu = 0`) and a dropped mean
  subtraction move the closure error by 3 and 2 orders of magnitude; from the
  1.0e-4 then published they move it to 0.47 and 4.0, 3.7 and 4.6 orders.
- 2026-10-31: stated a "worst relative deviation over Pe = 2 to 398" of
  0.016 %, as if the closure's agreement varied with the Peclet number. The
  closure is linear in the velocity, so `k ∝ Pe²` exactly: 0.016 % was the
  error at `n_r = 160`, the same at every Pe to round-off.
- 2026-10-31: stated that every boundary of the 2-D simulation is no-flux and
  that mass conservation is exact by construction. The zero-gradient end
  conditions let upwind carry `u' C` through the two end faces; mass was
  conserved because the slug never reached them. The ends now carry no flux,
  which moves no published number.
- 2026-12-22: stated that "a lumped axial dispersion coefficient becomes safe once
  the residence time is a few radial diffusion times" and that this is "not an
  order-of-magnitude margin". The settling times behind it are those of the growth rate
  of the variance. The variance itself, which a lumped coefficient predicts, is still
  30 % <!-- claim: variance_short_at_rate_5pct_modal --> short when the rate is within
  5 %, and is within 5 % only from τ = 1.24 <!-- claim: tau_variance_5pct_modal -->,
  18.2 <!-- claim: variance_5pct_equilibration_times --> equilibration times.
- 2026-12-22: stated that the second inferred value (Eq. 42) is left out "because the
  tube radius for those runs is not stated beside the calculation, and back-solving it
  implies a different tube". Eq. 42 prints the radius, 0.0252 cm, the same tube; Eqs. 42
  and 43 recompute to 7.85e-6 <!-- claim: taylor_D_eq42 --> and 8.02e-6 <!-- claim: taylor_D_eq43 -->
  cm²/s.
- 2026-12-22: the Reuse section advised to "Swap `velocity_deviation` for a turbulent
  profile, an annulus or a packed-bed velocity distribution" in the closure. The closure
  mixes radially by a constant molecular `D`, so that holds for laminar profiles only
  (an annulus also needs its own faces and weights); turbulent flow and packed beds need
  the radial profile of the eddy diffusivity or radial dispersion coefficient.
- 2026-12-22: stated that every axial-dispersion coefficient in an `S4` model, `J1.5`
  adsorption included, is a lumped stand-in for this calculation, and that the slug
  stays symmetric. The first holds for laminar flow in an open tube only; the slug is
  nearly symmetric, with a skewness of 0.28 <!-- claim: skewness_tau0.2 --> at τ = 0.2.
- 2027-01-02: stated that on a coarse mesh a band narrower than the numerical-dispersion
  floor "is never entered". The rate crosses such a band and leaves it through the top, so
  the first entry into a band is not a settling time.
- 2027-01-02: stated, without a condition, that the variance needs tens of equilibration
  times. That holds at high Peclet number. At a centreline Peclet number of 5 the
  variance is within 5 % after about 2 equilibration times (worked out for this
  correction, not on the page).
- 2027-01-02: the Reuse section did not say which axial dispersion to add to `k` in turbulent
  flow and in packed beds, nor that the velocity profile must be replaced there too. It also
  did not say that the radial coefficient must be divided by the `D` of `Pe`, that the
  molecular `D` must be added to the eddy diffusivity, or how a porosity that changes near
  the wall enters. The closed form of the floor holds in a frame that moves at the mean speed.
  In a fixed frame the part from the axial grid is twice as large for the parabola, and
  backward Euler adds `ū²Δt/2`.
