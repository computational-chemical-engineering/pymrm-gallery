# A2.5: Where the axial dispersion coefficient comes from

**Gas flowing through a packed bed spreads along the flow: by molecular diffusion
when the flow is slow, by mixing in the pores when it is fast. Edwards and
Richardson measured this with pulses of argon in air, and their formula follows
the 55 <!-- claim: n_fig9_markers --> points read from their figure with a mean
deviation of 11.75 % <!-- claim: eq18_vs_fig9_mean_abs_dev -->, for beads of
"0.0377-0.60 cm". That is the scatter of one laboratory about its own fit:
another laboratory's curve for air, drawn in the same paper, means a dispersion
coefficient 2.1 <!-- claim: eq18_over_sinclair_potter_re35 --> to 3.3 <!-- claim: eq18_over_sinclair_potter_low_end -->
times larger at Reynolds numbers
of 3.5 to 1.1, while Gunn and Pryce's points for argon, measured like that
curve by frequency response, lie much nearer the formula there (Gunn 1993, Figure 1). For finer particles the formula holds only at very low Reynolds
number; above that the measured coefficient is up to 4.0 <!-- claim: fig8_max_over_eq17 -->
times larger. A simulation of the experiment can
go wrong just as quietly: for their run with 0.3 cm beads at a Reynolds number of
24.6, a first-order upwind scheme with implicit Euler, on cells of 0.6 cm and with
half a cell per time step, returns 4.5 <!-- claim: upwind_n400_over_true --> times the true coefficient
from curves that look smooth.**

`A2.1` takes the axial-dispersion reactor as given. `A2.3` derives a dispersion
coefficient for a tube. This page is the experimental one: a pulse of argon in
air, two response curves, and the two-point moment method that turns them into
`D_L`.

- **Structures:** `S4` (1-D transient advection-dispersion)
- **Reference:** Edwards & Richardson (1968), Chem. Eng. Sci. 23(2) 109-123,
  doi:10.1016/0009-2509(68)87056-3
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`TracerBed` and `TwoZoneBed`, the simulated two-detector experiment,
  the moment inversion, the two-zone shape diagnostic and the finite-difference
  scheme of the paper's Appendix B), tested by
  `test_model.py`. The correlations, the fits and the bootstrap stay in the
  notebook.
- **Runtime:** about 940 s.

## Agreement

**Experimental**, against the markers digitised from Figure 9.

| Check | Result |
|---|---|
| Eq. (18) vs the Figure 9 markers | 11.75 % <!-- claim: eq18_vs_fig9_mean_abs_dev --> mean absolute deviation, bias 0.003 % <!-- claim: eq18_vs_fig9_bias --> |
| null: Eq. (15), no radial-mixing term | 29.91 % <!-- claim: eq15_vs_fig9_mean_abs_dev --> with a -29.83 % <!-- claim: eq15_vs_fig9_bias --> bias; 30 <!-- claim: n_points_above_pe2 --> of the 55 <!-- claim: n_fig9_markers --> points lie above its ceiling of Pe = 2 |
| the same form with γ and the eddy coefficient refitted | 19.7 % <!-- claim: eq15_refit_mean_abs_dev --> |
| the scheme of the paper's Appendix B at `u δt/δx` = 0.5 (chosen here; the paper does not print its steps) | returns 0.75 <!-- claim: appendix_b_D_ratio --> of the true `D_L`, as `1 − (u δt/δx)²` predicts |
| refit β to the digitised points (γ fixed) | 8.98 <!-- claim: beta_refit_gamma_fixed --> against the printed 9.7; block bootstrap 95 % interval 7.50 <!-- claim: beta_ci_gamma_fixed_lo --> to 9.94 <!-- claim: beta_ci_gamma_fixed_hi --> |
| refit both parameters, a *different* estimator | γ = 0.702 <!-- claim: gamma_refit_free -->, β = 8.58 <!-- claim: beta_refit_free --> |
| Eq. (18)'s constants from Eq. (17)'s | 1.28 % <!-- claim: eq18_coeff1_from_eq17_rel_dev --> and 0.31 % <!-- claim: eq18_coeff2_from_eq17_rel_dev --> |
| gas crossover Re, printed as 1.8 | 1.830 <!-- claim: gas_crossover_Re --> from printed values only, +1.7 % <!-- claim: gas_crossover_Re_rel_dev -->, not exact |
| Table 1 voidages vs 1 − bulk/material density | worst 0.0018 <!-- claim: voidage_density_resid_worst --> absolute over all eight rows |
| two-point moment inversion of a simulated experiment | 1.38e-5 <!-- claim: moment_recovery_rel_err_n3200 --> relative at n = 3200 (van Leer, limiter correction implicit, Crank-Nicolson otherwise), third order on successive grids |
| numerical dispersion predicted before the runs | `u h/2 + u²Δt/2` accounts for the excess to 0.42 % <!-- claim: numerical_dispersion_prediction_worst --> |
| two-zone model vs an independent closed form | 3.07e-5 <!-- claim: two_zone_vs_closed_form_rel_err --> at n = 2000, third order |
| deferred correction vs `newton` with `ConvFluxTVD`, same step equations | below 1e-7 <!-- claim: tvd_two_route_D_gap --> in the recovered `D_L` |

Deviations are `(model − measured)/measured` everywhere on the page. Every claim
has a row in the defect-injection table that fails its own check.

## The 11.75 % is a goodness of fit, not a prediction

γ and β were fitted by Edwards and Richardson to the very markers this page
digitises. What *is* independent:

- the **shape**. Eq. (15) has the right molecular branch and the right high-Re
  limit and still cannot exceed Pe = 2, where over half the data do.
- the **refit**. Recovering β from a fresh digitisation tests the extraction and
  the page-image transcription of Eq. (17) against each other. No difference from
  the printed 9.7 is claimed: each estimator's bootstrap interval is quoted
  beside its own estimate, and whether 9.7 falls inside the γ-fixed one is
  decided in the second decimal by the block size.
- the **location of the maximum**: Pe = 3.186 <!-- claim: eq18_pe_max --> at
  Re = 3.195 <!-- claim: eq18_re_at_pe_max -->, against the paper's own bound
  ("greater than 3"). Gunn (1993) puts a maximum at Re ≈ 4, but for his Figure 1's
  *combined* gas-phase set, not for E&R's alone. The second set in it, Gunn and
  Pryce's, was measured by an independent method (frequency response) and also
  rises above Pe = 2; Sinclair and Potter's curve, by the same method, shows no
  maximum.

## What the page adds

The measurement is an inverse problem, so the page simulates it. A pulse
propagated on a pymrm bed, sampled at two detectors and inverted with Eqs. (6)
and (7), returns the input `D_L`, and the numerical dispersion of the cheaper
schemes is **predicted before the runs**: `u h/2` for upwind plus `u²Δt/2` for
implicit Euler. At n = 400 the bare upwind scheme reports a dispersion
coefficient 4.5 <!-- claim: upwind_n400_over_true --> times the truth from
response curves that look perfectly smooth. That budget is the one of a first-order
upwind flux with implicit Euler. The scheme of the paper's Appendix B (central
differences, Du Fort-Frankel diffusion) has no `u h/2` term; its error lowers the
coefficient by the fraction `(u δt/δx)²`.

The fine-particle section turns the authors' own shape diagnostic round. They
report that for fine particles the computed second response curve peaks *later*
than the measured one and attribute it to channels forming. A two-zone bed
constrained to their measured `D_L` reproduces that sign when the zone holding
the smaller share of the void is the **slower** one, in all 8 <!-- claim: split_scan_sign_ok -->
distinct beds of the volume-split scan on
1000 cells and in all 8 <!-- claim: flux_scan_sign_ok --> of the flow-split
scan. Every bed of the volume-split scan was also run on 2000 cells: the sign
rule holds in 8 <!-- claim: split_scan_sign_ok_n2000 --> of 8 there too, the
largest change of a lag where the minority zone is slow is 7.9 % <!-- claim: split_lag_change_slow_minority -->,
where it is fast 48 % <!-- claim: split_lag_change_fast_minority -->: the
fast-minority lags are grid values good to about 50 %, not converged numbers.

The beds give the sign of the authors' Figure 15 and not its size. Read from the
figure, the computed peak is late by 0.21 <!-- claim: fig15_lag_over_width --> of the
measured curve's width at half height (reading error 0.02), it is 0.82 <!-- claim: fig15_height_ratio -->
times as high, and the difference of the two curves,
each scaled to its own peak, spans 42 % <!-- claim: fig15_resid --> of the peak
from its lowest to its highest value. The largest lag of the scans is 0.085 <!-- claim: split_scan_lag_over_width_max -->
in the same units, 2.5 <!-- claim: fig15_lag_over_scan_max -->
times smaller. A slow zone alone is therefore
not shown to be enough.

As a fraction of the transit time, on matched grids of 3200 cells the
largest lag is 0.49 % <!-- claim: flux_scan_lag_max_n3200 --> of the transit time
at the published slice and 1.34 % <!-- claim: split_scan_lag_max_n3200 --> once
the volume fraction moves, a ratio of 2.73 <!-- claim: lag_ratio_matched_n3200 -->
(2.93 <!-- claim: lag_ratio_matched_n1600 -->
on 1600 cells); the shape residual
reaches 18.0 % <!-- claim: split_scan_resid_max --> on 1000 cells and moves by
1.2 % <!-- claim: split_resid_change_fine --> on 2000.

The time step is Crank-Nicolson on the upwind and diffusive operator with the van
Leer limiter correction implicit. Its step equations are solved by deferred
correction on one factorisation; `newton` with `ConvFluxTVD` solves the same
equations, agrees to the bound above and is slower here, so it is the check, not
the production route.

## Honest limits

- The 11.75 % <!-- claim: eq18_vs_fig9_mean_abs_dev --> is the scatter of one
  laboratory's data about its own fit; see the comparison with Sinclair and Potter
  above.
- The plug-flow map holds for the fitted bead sizes only; for the finer
  particles of Figure 8 only at very low Reynolds number.
- The two-zone section shows sufficiency for the *sign* of the discrepancy only.
- No particle-size test. Figure 9's five marker shapes were deliberately not
  extracted, because Eq. (18) contains no particle-size term.
- One gas pair only, so the ν in Re is untested. The authors say so themselves.
- The extraction was audited and corrected: four merged clusters re-fitted glyph
  by glyph, one row moved off a bare stretch of the dashed curve, one missed
  marker added, three glyphs still fused and listed in the sidecar with the
  measured effect of including the most nearly resolvable of them. The figure
  review is **pending and non-blocking**.
- The solver diagnostics are complementary but **not jointly sufficient**:
  reading the voidage off the adjacent row of Table 1 moves `u` by 6.1 % <!-- claim: parameter_chain_u_shift -->
  and `D_L` by 6.9 % <!-- claim: parameter_chain_D_L_shift_unseen -->
  and moves no diagnostic on
  the page beyond its fifth decimal.
- One printed check does not come out. The liquid crossover Reynolds number
  needs ν ≈ 0.0180 <!-- claim: liquid_crossover_nu_implied --> cm²/s where water at
  20 °C is 0.0100. Stated, not repaired.
- Figure 15's detector separation is **not printed**. The reconstruction assumes
  Figure 13's; the page reports what the paper's other test section gives.
- The outlet boundary condition is a **measured** blind spot: with the bed as
  published, an absorbing outlet and an outflow face return identical numbers.

## Reproduce

```bash
cd pages/A2.5-edwards-richardson-dispersion
jupytext --sync index.py      # index.py is the source; index.ipynb is paired with it
jupyter nbconvert --to notebook --execute --inplace index.ipynb
GALLERY_OFFLINE=1 python -m pytest -q test_model.py
```

No PDF needed: the six datasets are committed CSVs. The script that read Figure 9
from a render of the page is not in the repository.

## Corrections

- 2026-12-27: the reuse section called `simulate_experiment` "a complete virtual tracer
  experiment" without saying that its default time step was implicit Euler, which adds
  `u²Δt/2` to the coefficient it returns. The default is now Crank-Nicolson, and the
  condition on `D_L/u` is stated.
- 2026-12-27: offered Gunn's maximum as "another reader of the same figure put the
  maximum here" and denied that it is "an independent determination". His Figure 1 is his own plot, and he presents
  the two sets in it as two independent methods, frequency response and pulse
  response (p. 335).
- 2026-12-27: the docstring of `simulate_experiment` presented one pulse with two
  detectors as the experiment of the authors. Edwards and Richardson had one detector at the outlet and
  used two lengths of bed (p. 110).
- 2026-12-27: called page J1.5 "the same operator with adsorption". It solves one
  sphere, without convection; J1.10 has the column.
- 2026-12-27: stated that for an adsorbent "the fraction of the stagnant zone must
  carry the capacity of the solid" in `TwoZoneBed`. Its constructor does not allow
  that; the argument `capacity2` now does.
- 2026-12-22: stated "Not answerable from the paper" of whether a discrepancy like that of its
  two-zone bed would have been visible to the authors, and that the page "reproduces the sign and the order of magnitude" of
  it. Figure 15 prints it: a lag of 0.21 <!-- claim: fig15_lag_over_width --> of the
  width at half height, 2.5 <!-- claim: fig15_lag_over_scan_max --> times the largest
  one of the two-zone beds, which reproduce the sign only.
- 2026-12-22: stated that Appendix B tested convergence "by halving the intervals"
  and that "this page shows what the untested version costs". The authors refined
  with δx/2 and δt/4, and their scheme has no `u h/2` term: at `u δt/δx` = 0.5 (chosen here; the paper does not print its steps) it
  returns 0.75 <!-- claim: appendix_b_D_ratio --> of `D_L`, where the page's upwind
  scheme overestimates it.
- 2026-12-22: quoted "the transition is sharper with the material with the narrowest
  size range, occurring only at velocities near those giving rise to bed expansion"
  without the parenthesis after "size range", which names the 0.0097 cm glass, and concluded
  that "the paper is in tension with itself here". The sentence is about the beads of
  Figure 15 only, and Figure 8 agrees with it: the first marker more than 20 % above
  the plateau is at 28 % <!-- claim: fig8_departure_over_umf_diakon --> of the minimum
  fluidisation velocity for the diakon, 34 % <!-- claim: fig8_departure_over_umf_sand -->
  for the sand and 55 % <!-- claim: fig8_departure_over_umf_glass --> for the glass.
- 2026-10-31: stated that the two-zone sign rule holds "in 10 of the 12 volume
  splits scanned, and in all 8 of the 8 where the peak moves by more than
  0.05 %", with two exceptions at θ₁ = 0.35 and 0.65, and a largest lag of 1.14 %
  with an 18.7 % shape residual. The 12 rows were 8 distinct beds: (θ₁, u₁/u₂)
  and (1 − θ₁, u₂/u₁) are the same bed with the zones renamed, and the two
  exceptions were one bed counted twice. That exception was the 500-cell grid:
  on 1000 cells the rule holds in all 8 beds, 7 <!-- claim: split_scan_above_floor -->
  of them above 0.05 %, and the same on 2000 cells (7 <!-- claim: split_scan_above_floor_n2000 -->
  above 0.05 %); the largest lag
  and residual are 1.33 % <!-- claim: split_scan_lag_max --> and 18.0 % on
  1000 cells.
- 2026-10-31: stated that the peak displacement "more than quadruples" when the
  volume fraction moves; the numbers then published, 0.36 % and 1.14 %, give a
  factor 3.2, and on matched refined grids it is 2.93 on 1600 cells and 2.73 <!-- claim: lag_ratio_matched_n3200 -->
  on 3200.
- 2026-10-31: stated that the recovered velocity is exact because
  `Δt̄ = Δx/u` "holds in the discrete system too for a uniform velocity". It
  holds to round-off for a linear scheme (bare upwind, with implicit Euler or
  Crank-Nicolson); the nonlinear van Leer limiter breaks it, and with the limiter
  it is a discretisation error, 3.3e-6 <!-- claim: v5_u_ratio_dev --> at n = 800
  and 4.9e-7 <!-- claim: fig13_u_rel_err --> at n = 1600, order 2.7 <!-- claim: u_ratio_order -->.
- 2026-10-31: stated that seven merged-cluster centres were re-fitted. The
  sidecar replaces ten rows by eleven re-fitted centres; seven of the ten
  replaced rows moved by 5 px or more.
