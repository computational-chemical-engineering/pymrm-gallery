# A3.15: Graetz–Nusselt problem

In 1882 Leo Graetz measured the thermal conductivity of liquids from the cooling
of a laminar stream in a tube, and fitted two constants of his temperature series
to three of his own runs because he had not calculated them. This page calculates
them, for a developed laminar profile, constant properties and a wall at the
temperature of the cooling water, so that nothing is left to fit. The three runs
then give conductivities that differ by 15.6 % <!-- claim: kc_spread_calibration_unfitted -->
between the lowest and the highest flow, and his mean for water falls by
21.6 % <!-- claim: k_drop_unfitted_water -->. **So the apparatus did not behave as the
model says, and the fitted constants hid it.** A warm water layer on the outside of
the tube, which Graetz saw, would, with its resistance fitted to the same three runs, bring
his water runs at different flows into line but not his alcohol runs, and it would put water 15 % <!-- claim: film_k_water_over_his -->
above his value: a candidate, not a diagnosis.

- **Structure:** `S6` (2-D PDE)
- **Reference:** Graetz (1882), *Ueber die Wärmeleitungsfähigkeit von
  Flüssigkeiten. Erste Abhandlung*, Annalen der Physik **254**(1) 79–94,
  doi:10.1002/andp.18822540106
- **Data:** tier 1, 51 measured runs on six liquids, transcribed from the
  300 dpi page bitmaps

## What the paper does, and where it stops

Graetz's problem was not heat transfer; it was measuring the conductivity of
liquids with a flow calorimeter. To read his instrument he had to solve

$$2\alpha(1-r^2/R^2)\,\partial u/\partial z = a^2\,\big(u_{rr} + u_r/r\big),$$

which is the problem now named after him. He gets the eigenvalues, and then
stops:

> "Es wäre natürlich von wesentlichem Vortheil, wenn sich die $p_i$ bestimmt
> durch $R$ und $\mu_i$ ausdrücken liessen. Indess gehört dazu eine eingehende
> Untersuchung der Function $V(r,\beta,R)$, die wahrscheinlich nicht einfach
> ist … Für physikalische Zwecke lassen sich dagegen die $p_i$ sehr einfach als
> Constanten des Apparates experimentell bestimmen."

He fits $p_1$, $p_2$ **and** $k/c$ to three runs at three pressure heads.

## How it is solved

`GraetzTube` (`model.py`) puts the parabolic problem on the pymrm operators:
`construct_div(nu=1)` radially, van Leer face values axially with the exact
Jacobian from `ConvFluxTVD`, and `newton(damping="monotone", stagnation=True)`.
Van Leer deferred correction on one LU of the upwind operator solves the same
equations as a second route; it lands on the Newton field to below
1e-10 <!-- claim: newton_vs_deferred_field --> and is faster on these grids, but
only under-relaxed: at $\omega = 1$ it settles into a period-two cycle. The
eigenfunction route (shooting plus projection) shares no code with the solve.

## Agreement

Against what the paper prints:

| Check | Result |
|---|---|
| his power series for $V(\mu)=0$, vs exact rationals | 3 <!-- claim: series_coeffs_right_to_printed_digits --> of his 5 non-trivial coefficients right to every printed digit; $\mu^8$ off by 0.58 % <!-- claim: series_coeff_mu8_printed_err -->, $\mu^{10}$ by 2.4 % <!-- claim: series_coeff_mu10_printed_err --> |
| $\mu_1 = 2.7043$ | 2.4e-5 <!-- claim: mu1_printed_rel_err --> |
| the four $J_0$ zeros of his plug-flow case | worst 4.3e-5 <!-- claim: bessel_zeros_printed_max_err --> |
| $\mu_2 = 6.50$ | **2.7 % <!-- claim: mu2_printed_rel_err --> low**; his series, cut off at $\mu^{10}$, has no second root |
| his calibration re-solved, $\log p_1$ | 2.3e-5 <!-- claim: calibration_logp1_abs_err --> |
| his working formula vs his own $k/c$ column, 51 runs | 0.71 % <!-- claim: formula_reproduces_kc_mean_dev --> mean |

Against limits he did not state:

| Check | Result |
|---|---|
| Lévêque constant $2/(\Gamma(4/3)\,9^{1/3}) = 1.076732$, derived | 2.9e-4 <!-- claim: leveque_const_rel_err --> at 400 x 160 cells, order 2.0 |
| $\mathrm{Nu}_\infty = \mu_1^2/2$ | 3.65679 <!-- claim: nu_infinity -->; his own first root gives 3.6566 <!-- claim: nu_infinity_from_printed_mu1 --> |
| 2-D solve vs eigenfunction projection (no shared code) | $\mu_1$ 5.5e-6 <!-- claim: mu1_rel_err_2d -->, $p_1$ 4.2e-4 <!-- claim: p1_rel_err_2d -->, $p_{1,\text{area}}$ 4.3e-4 <!-- claim: p1_area_rel_err_2d --> |
| observed order in $\mu_1$, axial / radial (successive differences) | 1.94 / 2.00, both bounds checked on every run |

**The 5.5e-6 is not the accuracy of the solve.** At $n_z = 600$, $n_r = 128$ the
axial error is +5.9e-5 <!-- claim: mu1_err_axial_component_n600 --> and the radial
-5.3e-5 <!-- claim: mu1_err_radial_component_n128 -->, each measured on its own
ladder without the published grid; they cancel. Their sum reproduces the error of
the two grids not used to build them to below 2e-6. The solver's accuracy there is
that of the larger component.

## Printed defects

- **The exponent in the working formula on page 90 reads 2.4013**, where page 87
  derives 2.7043. Inverting the formula for all 51 runs decides it: 0.71 % mean
  deviation from his own $k/c$ column with 2.7043, 26.3 % <!-- claim: formula_misprint_kc_mean_dev -->
  with 2.4013. (2.401 is the brass-wall-corrected Bessel root four pages
  earlier, a plausible compositor's substitution, but the data settle it, not the
  guess.)
- **Two series coefficients are slightly wrong**, found against an independent
  exact-rational solution of his own recurrence: $\mu^8$ by 0.58 % and $\mu^{10}$ by
  2.4 % <!-- claim: series_coeff_mu10_printed_err -->. One digit of the $\mu^{10}$
  coefficient is damaged on the scan. It is read as a 9: with 9 his polynomial has
  its first root at 2.7044 <!-- claim: poly_root_mu1_read_9 -->, with 3 at
  2.7046 <!-- claim: poly_root_mu1_read_3 -->, and he prints 2.7043. The exact
  coefficient, 9.2671e-9 <!-- claim: series_coeff_mu10_exact -->, agrees: read as a 3
  the printed one would be 62 % <!-- claim: series_coeff_mu10_err_if_read_3 --> too
  small.
- **In 6 <!-- claim: runs_kc_off_own_formula --> runs the printed $k/c$ does not follow
  from the printed temperatures and flow** by his own formula, by more than one per
  cent. The page lists them.

## The result: the fitted constants hid a disagreement with the model

His calibration has three constants and three observations, so it fits exactly
and proves nothing. Substituting the computed amplitudes removes the fit, and
those three runs then **no longer agree on a single $k/c$: they spread by
15.6 % <!-- claim: kc_spread_calibration_unfitted -->, highest at the lowest
flow**, against 0.77 % <!-- claim: kc_spread_thermometry_sigma --> propagated from
the half-division reading error of the 1/10-degree thermometers he describes:
20.4 <!-- claim: kc_spread_significance --> sigma on his *stated* thermometry. That
budget carries E₁ and E₂ only. With the bath thermometer, a 1 % weighing error and no
√5 averaging it comes down to 6.5 <!-- claim: kc_spread_significance_wide --> sigma.
All of this is reading error only: repeat runs of one liquid at one head scatter by
up to 5.7 % <!-- claim: repeat_run_scatter_largest --> (standard deviation, partly
because their temperatures differ).

**Runs that were not fitted show the same excess at the lowest head.** Graetz sets
this test himself on page 89 (whether it matters which pressure head you use) and
asserts on page 90 that it passes. Largest difference between the mean $k/c$ per
head, for the liquids measured at three heads:

| liquid | runs | his fitted $p_i$ | computed $p_i$ |
|---|---|---|---|
| water | 13 | 3.6 % <!-- claim: kc_spread_out_of_sample_water_fitted --> | **17.0 % <!-- claim: kc_spread_out_of_sample_water -->** |
| copper sulfate | 11 | 4.8 % <!-- claim: kc_spread_out_of_sample_cuso4_fitted --> | **20.9 % <!-- claim: kc_spread_out_of_sample_cuso4 -->** |
| alcohol | 7 | 7.2 % <!-- claim: kc_spread_out_of_sample_alcohol_fitted --> | **17.8 % <!-- claim: kc_spread_out_of_sample_alcohol -->** |

The spread rests on the lowest head, which has one run for water, one for alcohol
and two for copper sulfate (one of them starred, that is, fitted):
3 <!-- claim: runs_at_lowest_head_never_fitted --> of the
4 <!-- claim: runs_at_lowest_head --> runs at the lowest head were never fitted.
Between the upper and middle heads alone the largest difference is
6.9 % <!-- claim: kc_middle_over_upper_head_largest -->, and for alcohol it has the
opposite sign, -2.7 % <!-- claim: kc_middle_over_upper_head_alcohol -->. The unstarred
copper-sulfate run at the lowest head contradicts its own printed temperatures;
without it copper sulfate spreads by
15.8 % <!-- claim: kc_spread_cuso4_without_inconsistent_run -->. That leaves
2 <!-- claim: runs_at_lowest_head_never_fitted_consistent --> consistent runs at the
lowest head that were never fitted, one of water and one of alcohol.

The spread is not made by the calculation. 20 modes give the same three $k/c$ as 10
to below 1e-12 <!-- claim: kc_10_vs_20_modes -->, and inverting through the 2-D
solver's own $\theta_{\rm cup}(x)$ with *no eigenfunction anywhere* gives
15.6 % <!-- claim: kc_spread_2d_route -->.

Removing the fit moves every conductivity down, by
16.6 % <!-- claim: k_drop_unfitted_least --> to
24.5 % <!-- claim: k_drop_unfitted_most -->, and destroys the agreement he had
with Lorberg's recomputation of Weber (rows `k_water_graetz_30C` and
`k_water_lorberg_carried_30C` of the constants file). So
the empirical calibration was absorbing a systematic effect
that his own method could not see, and computing the constants makes his numbers
*worse*.

## What the effect could be

Graetz reports a layer of warmer water on the outside of the tube, which he swept
with a brush (p. 82). One film resistance for the whole apparatus, fitted to the three
starred rows, brings those from 15.6 to 2.3 % <!-- claim: film_spread_starred -->, the
water runs from 17.0 to 2.8 % <!-- claim: film_spread_water --> and copper sulfate
from 20.9 to 8.6 % <!-- claim: film_spread_cuso4 -->. But it leaves alcohol at
14.9 % <!-- claim: film_spread_alcohol -->, takes sodium chloride to
4.0 % <!-- claim: film_spread_nacl --> and puts $k$ of water
15 % <!-- claim: film_k_water_over_his --> above his value: a candidate, not a
diagnosis. A developing velocity profile is excluded as the explanation. At the upper
head the profile of water needs 4.6 cm to develop <!-- claim: entrance_length_water_head_I -->
of the 9.8 cm tube (with 0.8 mPa s, a value
not in the paper), but correcting for that
would widen the spread.

## Corrections

- 2026-12-27: the Reuse advice named `inv_pe2` a term for axial dispersion. It is axial
  conduction with the feed value imposed at x = 0; without a cooled feed line the outlet
  temperature then comes out too high, and in a short tube the correction can have the
  wrong sign.
- 2026-12-27: the Reuse advice said that the asymptotic Nusselt number is wrong by an order of
  magnitude in the entrance. A factor of ten holds only very close to the inlet.
- 2026-12-27: the Reuse advice called Graetz's test on the other liquids the right one. His
  fitted constants pass it, and the departure from the model stays hidden.
- 2026-12-27: called this problem the ancestor of every entrance-length correlation. That was not
  checked against a source.
- 2026-12-27: the opening did not say that the resistance of the water layer is fitted to the same
  three runs.
- 2026-12-27: said that both variants of §8j are compared with a closed form (the slab is compared
  with a balance), that A2.3 is the only other `S6` page (there are many), and that the error of
  the larger axis is the one to quote (errors of equal sign add).
- 2026-12-22: stated that the bath thermometer, a 1 % weighing error and no averaging
  together leave 8.0 sigma. That row had left out the weighing error; with all three it
  is 6.5 <!-- claim: kc_spread_significance_wide -->.
- 2026-12-22: rested the result on 48 runs that were never fitted. The spread rests on
  the four runs at the lowest head, three of them never fitted.
- 2026-12-22: stated that a temperature error costs 3.1 times more at the upper head
  than at the lowest. That is the ratio for one relative error in the outlet
  temperature; for one thermometer error it is
  2.1 <!-- claim: head_I_over_III_kc_error -->.
- 2026-12-22: stated that the $\mu^{10}$ coefficient is a factor of 2.65 out. A
  damaged 9 had been read as a 3; it is
  2.4 % <!-- claim: series_coeff_mu10_printed_err --> out.
- 2026-12-22: recommended `nu_r=0` for a slab and an edited wall condition for a
  reacting wall. The cross-section means kept the weights of the tube, and `nusselt`
  did not subtract the wall value. Both now follow the geometry and the wall: a slab
  gives 7.54 <!-- claim: nusselt_slab_hydraulic_diameter --> on the hydraulic
  diameter, and $\mathrm{Bi} = 10$ gives
  3.76 <!-- claim: nusselt_wall_resistance_bi10 -->.
- 2026-12-22: stated that his series cannot supply the asymptotic Nusselt number. It
  can: it is $\mu_1^2/2$, and his printed root gives
  3.6566 <!-- claim: nu_infinity_from_printed_mu1 -->. Only the entrance law is outside
  the series.
- 2026-10-31: gave the radial observed order of the 2-D solve as 2.12. It was
  read against the exact eigenvalue on a ladder at $n_z = 800$, whose own axial
  error (+3.3e-5, printed in §3b) sits in every rung. From successive
  differences, which cancel it, the order is 2.00 (2.01 and 2.00 on the
  triples); the axial order stays 1.94.
- 2026-10-31: stated that the solver's honest accuracy at the published grid is
  about 4.5e-5 in $\mu_1$, from refining one axis alone (600/256: 4.5e-5 <!-- claim: mu1_rel_err_600x256 -->,
  1200/128: 3.8e-5 <!-- claim: mu1_rel_err_1200x128 -->).
  Those grids still cancel partly. The
  components at the published grid are +5.9e-5 (axial) and -5.3e-5 (radial).
- 2026-10-31: gave the order of the Lévêque ladder as 1.9. It was fitted against
  the exact constant, which the ladder does not reach: the Richardson limits of
  its last pairs remain 3e-5 to 4e-5 <!-- claim: leveque_richardson_rel_err -->
  from it. From successive differences the order is 2.0.
- 2026-10-31: said the axial-conduction shift in the 2-D solve gives C = -4.6091,
  0.7 % from the perturbation result. -4.6091 was C at Pe = 80 on 300 x 64 cells,
  fitted up to the outlet, where the zero-gradient condition (a real one once
  axial conduction is in) acts on the last cells. Fitted before the outlet, C
  agrees with the perturbation result to below 1e-3 <!-- claim: axial_pert_rel_gap -->
  once extrapolated to large Pe.
- 2026-10-31: said first-order upwind needs 16 times the cells of the van Leer
  scheme for the same error. With orders 1 and 2 the factor grows with the
  accuracy asked: about 15 <!-- claim: upwind_cells_factor_n75 --> at the axial
  error of 75 van Leer cells, about 50 at 300.
- 2026-10-31: said the lowest head gives the highest $k/c$ on four liquids; it
  does on all five liquids measured at more than one head.
- 2026-10-31: said the amplitudes were computed two independent ways. Only
  $p_1$ (cup and area mean) has a second route, the far-field decay of the 2-D
  solve; $p_2$ to $p_{10}$ come from the projection alone, and the 2-D solve
  confirms the summed series at the calibration runs.

## Files

```
index.py           the page source (jupytext percent format), paired with index.ipynb
index.ipynb        the executed notebook
model.py           GraetzTube (2-D solve, two solver routes), the eigenfunction route
                   with and without a wall resistance, the exact series, the k/c inversion
test_model.py      fast checks of model.py and two stored claims
meta.yaml          page metadata
agreement.json     the claims, format 2, written by the last cell
data/graetz-1882-observations.csv       all 51 runs of his Section 4
data/graetz-1882-printed-constants.csv  every constant printed in Sections 2-4
```

Runtime about 190 s.

## Cite the source, not this page

Graetz, L., *Ueber die Wärmeleitungsfähigkeit von Flüssigkeiten. Erste
Abhandlung*, Annalen der Physik **254**(1) 79–94 (1882).
Nusselt's part in the problem (1910) is credited through Bird, Stewart and Lightfoot,
*Transport Phenomena*, 2nd ed. (2002), p. 382; his paper was not read here.
The catalogue records this as "Graetz (1883)"; the paper is signed *München,
15. Oct. 1882*. The *zweite Abhandlung*, Ann. Phys. **261** (1885), is a
different paper and was not read here.
