# I1.2: Light-off in a monolithic catalytic converter

A cold converter meets hot exhaust at 600 <!-- claim: stated_T_g_in_case1_K --> K: the gas first heats a large lump of
ceramic, and after 40 s only about a fifth of the CO is converted. Then the wall
ignites near the outlet, and the hot spot walks *upstream* against the flow
until it sits at the inlet. **Now start with the wall at 750 <!-- claim: stated_T_s0_case2_K --> K and send in cold
exhaust that is rich in unburned fuel, as in a sudden deceleration: the upstream
part of the wall cools, but the hottest point, farther downstream, gets 241 <!-- claim: paper_temperature_rise_K --> °C
above the starting temperature in the paper (236 <!-- claim: temperature_rise_K --> °C here) before it cools as
well.** Whether the wall gets hotter depends on the exhaust and on the starting
temperature of the wall together: the leaner exhaust of the cold start, fed just as
cold, raises the hottest point by less than 10 <!-- claim: case2_case1_gas_rise_K --> °C from 750 <!-- claim: stated_T_s0_case2_K --> K, but by more than 100 <!-- claim: lean_gas_rise_from_cooler_wall_K --> °C from 675 <!-- claim: cooler_wall_start_K --> K, where the rich
exhaust gives no rise.

- **Structures:** `S4` (transient 1-D convection and reaction), `S7` (two-phase
  gas/solid with interfacial transfer)
- **Reference:** Oh, S. H.; Cavendish, J. C. (1982), *Ind. Eng. Chem. Prod. Res.
  Dev.* 21(1) 29–37, doi:10.1021/i300005a006
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`OhCavendish` for Table I and the kinetics, `Feed` for a case, and
  `Monolith`, the twelve-field channel on one grid with constant operators,
  `NumJac` and one bounded `newton` call per backward-Euler step; `march` with
  root-found events, and `peak`, which removes the sampling error of a maximum
  in time), tested by
  `test_model.py`.
- **Runtime:** about 9 minutes on a busy machine, half of it the defect-injection table, which
  re-runs every transient result with one defect in place.
- `data/`: Table I (parameters), Table II (cell density), the printed case-2
  results and five times read from Figures 2 and 4, each with its `.meta.yaml`
  provenance sidecar.

## Agreement

**All six numbers of Table III within 0.9 <!-- claim: table3_T_max_abs_dev_pct --> % and
1.25 <!-- claim: table3_x_max_dev_cells --> cells, no parameter adjusted.** One of three tabulated Nusselt numbers was chosen with that table.
0.63 <!-- claim: table3_T_mean_abs_dev_pct --> %
mean absolute deviation in the peak wall temperature (990.4 <!-- claim: table3_T_model_1.675e-03 -->,
986.1 <!-- claim: table3_T_model_1.675e-02 --> and 966.9 <!-- claim: table3_T_model_1.675e-01 --> K
against 996 <!-- claim: paper_T_s_max_1.675e-03 -->, 991 <!-- claim: paper_T_s_max_1.675e-02 -->
and 975 <!-- claim: paper_T_s_max_1.675e-01 --> K), and at worst
1.25 <!-- claim: table3_x_max_dev_cells --> cells of the paper's own grid in its
location. Both trends reproduced: raising the solid conductivity lowers the peak
and moves it downstream. The transient rise is 236 <!-- claim: temperature_rise_K --> °C
against their 241 <!-- claim: paper_temperature_rise_K -->, and the peak is
reached at 9.73 <!-- claim: table3_t_peak_1.675e-02 --> s with a 0.05 s step
and at 9.76 <!-- claim: t_peak_dt_richardson_s --> s extrapolated in the step
(first-order Richardson), 3.4 <!-- claim: t_peak_dt_richardson_dev_pct --> %
before their 10.1 <!-- claim: paper_t_peak_s --> s. The wall at the inlet ends
97.9 <!-- claim: overshoot_K --> K above the adiabatic temperature on 80 cells;
that value is first order in the grid, and its Richardson estimate is about
108 <!-- claim: overshoot_richardson_K --> K.

Free checks that test different things: Table II reproduces from the cell
density and the stated wall thickness alone to 0.09 <!-- claim: table2_geometry_max_dev_pct --> %;
the Lewis number of H₂ comes out 3.89 <!-- claim: lewis_H2 --> against the
about 4 <!-- claim: paper_lewis_H2 --> the paper states, which tests the
diffusivities, the gas conductivity correlation and the assumed molecular weight
together. The species balance closes below 1e-7 <!-- claim: species_balance_closure -->
of the smallest species flux fed at every time level, and the energy balance below
1e-10 <!-- claim: energy_balance_net_closure --> of the heat released.

Light-off (compared with a reading of the paper's Fig. 4): 47.12 <!-- claim: lightoff_CO_s --> s
to 50 % CO conversion against 47.1 <!-- claim: paper_fig4_lightoff_CO_s --> s, read with an error of
0.3 <!-- claim: paper_fig4_read_error_s --> s. It is root-found on the step that crosses it and moves by
0.45 <!-- claim: lightoff_grid_dt_spread_s --> s over a fourfold change in grid
and a fourfold change in time step. Extrapolated in both it is
46.7 <!-- claim: lightoff_richardson_s --> s, 0.4 s before the reading: agreement within about 1 %, not within the
reading error.

**The Table III residual is a bias, not scatter, and it is not the grid.** All
three temperatures are low by roughly the same fraction; the value changes by
1.5 <!-- claim: case2_change_80_320_K --> K over a fourfold grid refinement while
the gap to the paper is 4.9 <!-- claim: table3_gap_to_paper_std_K --> K. Most of it
goes with the assumed molar mass of the exhaust: nitrogen's 28.01 g/mol instead of
air's 28.97 brings the mean deviation from 0.63 <!-- claim: table3_T_mean_abs_dev_pct --> % to
0.14 <!-- claim: table3_N2_T_mean_abs_dev_pct --> %. The paper does not state its value (for the gas
conductivity it takes nitrogen's), so this shows that a 3 % change in one input is enough to explain most of
the residual, not what the authors used. The time of the peak
does not improve; it stays 3.6 <!-- claim: table3_N2_t_peak_dev_pct --> % early at the same step.

## Provenance: tier 6, not experimental

The paper reports **no measured converter response**: every temperature, conversion
and light-off curve in it is computed. Some of its inputs rest on measurements, among them the
case-2 exhaust composition (engine-out concentrations of a decelerating car, Mondt
1981) and the pre-exponential factors of the rates (recycle-reactor data, Schlatter
and Chou 1978). The page is therefore checked against a published computed
solution, from a Galerkin discretisation integrated with GEAR. Do not describe it
as validated against experiment.

The asymmetry between the two cases is the thing an integrator should know:
**case 2 (step decrease) has printed numbers; case 1 (light-off) is reported only
as figures.** The figures can be read: the light-off time is compared with the
standard curve of Figure 4, and the walk of the hot spot with curve B of Figure 2.

## Five things the paper needs and does not print

The first three come from the channel geometry or from a source the paper names,
the fourth from standard thermochemistry, and the fifth is assumed:

1. **`S`**, geometric area per unit volume, follows from the channel geometry,
   `S = 2*eps/R_h`. Checked by reproducing all six numbers of Table II from the
   cell density and the stated wall thickness.
2. **`D_i`**, the Slattery and Bird formula the paper cites (Bird et al. 1960,
   p. 505). Checked against the paper's own statement that H₂ has a Lewis number
   near 4.
3. **`Nu_inf`, `Sh_inf`**: the paper says only "constant wall heat flux, Shah
   and London (1971)", which for a square duct is two different numbers (H1 and
   H2); the constant-temperature value (T) is run as a third. Table III is used as the arbiter; the page prints what each
   alternative gives.
4. **`(-dH)_i`**, standard formation enthalpies, water as vapour. Table III: with
   liquid water the peak is 1008 <!-- claim: liquid_water_T_max_K --> K instead of
   986 <!-- claim: table3_T_model_1.675e-02 --> K (paper 991 <!-- claim: paper_T_s_max_1.675e-02 --> K).
5. **`M`**, the mean molar mass, taken as that of air. It sets the molar flow of
   fuel; Table III responds to it (see Agreement).

## Two readings of the printed equations, and how they were settled

Equation 12 is printed as `d(C_ps*T_s)/dt`, not `C_ps*dT_s/dt`, and the
Nomenclature confirms it with `Psi = (1-eps)*rho_s*[C_ps + T_s*dC_ps/dT_s]`.
With the tabulated `C_ps` the two readings differ by a factor of
2.1 <!-- claim: inertia_ratio_300K --> in effective thermal inertia at the start
of case 1. The page runs both and lets Table III choose; the time of the peak
discriminates much more sharply than the peak temperature.

`R_h` is defined in the paper as `2*(area/perimeter)`, that is **half** the usual
hydraulic diameter, which is why eqs 17 and 18 divide by `2*R_h`. Table II
confirms the reading.

## The propylene basis of K2 and K3

Oh and Cavendish's adsorption constants are those of Voltz et al. (1973),
converted with the propylene ppm taken at face value. Voltz et al. define the
propylene concentration in their rate equations as ppm of propylene measured as
C6 by flame ionisation, half the propylene ppm, and their own calculated curves
confirm that reading (`C2.13`). On that basis the pre-exponentials of K2 and K3
for propylene mole fractions would be half and a quarter of those in eq 6.
The page keeps Oh and Cavendish's printed constants, since it reproduces their
model; the effect of the other basis on light-off is not computed.

## pymrm points recorded here

1. **Bounds keep Newton on the physical root.** The inhibition denominator of the
   kinetics gives the residual roots with negative mole fractions; without bounds,
   full Newton steps can take the first step of case 2 to one of them and report
   convergence (with a first step of 0.05 s they do so on 160 cells, not on 80 or 320;
   with other steps, on other grids). `bounds=` with every
   mole fraction in `[0, y_in]` and the temperatures in a range where the rates
   are defined is the guard used here, with `damping="monotone"`.
2. **Check every step.** With the old-time accumulation term given the wrong
   sign, `newton` stops on the temperature bound with status 8 ("stopped on a
   bound"); a march that does not check `success` reads that as a result. Here a
   step that does not converge raises `StepFailed`.
3. **A first-order outlet is `{"outflow": True}`.** The gas equations have no
   outlet condition; a zero-gradient dictionary imposes one and extrapolates the
   face. With the outflow marker the face is the last cell and both balances close
   to the Newton tolerance.
4. **A refined extreme is still a fixed-step value.** Refining the peak in time
   over the length of one step removes the sampling error of up to half a step,
   but not backward Euler's own first-order error. The two can have opposite
   signs: at the step of the Table III runs the refined peak time
   (9.73 <!-- claim: table3_t_peak_1.675e-02 --> s) is earlier than both the sampled one and the
   extrapolated one (9.76 <!-- claim: t_peak_dt_richardson_s --> s). Extrapolate in
   the step before comparing with a reference. The light-off root differs from
   linear interpolation between levels by milliseconds, far inside the
   refinement spread.
5. **Nothing that touches a DataFrame belongs inside the residual.** Resolve the
   parameter table to plain floats before the time loop (`OhCavendish.from_table`).

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/I1.2-catalytic-converter-lightoff/index.py   # after editing index.py
python scripts/run_kernels.py pages/I1.2-catalytic-converter-lightoff
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/I1.2-catalytic-converter-lightoff/test_model.py
```

No PDF is needed to rebuild: all four datasets are committed CSVs.

## Corrections

- 2026-12-26: stated "The fuel is essential: with the exhaust composition of the cold start, the same cooling raises the wall by less than 10 °C." The rise depends on the exhaust and on the wall temperature together: with the exhaust of the cold start the hottest point rises by less than 10 <!-- claim: case2_case1_gas_rise_K --> °C from 750 <!-- claim: stated_T_s0_case2_K --> K, but by more than 100 <!-- claim: lean_gas_rise_from_cooler_wall_K --> °C from 675 <!-- claim: cooler_wall_start_K --> K, where the rich exhaust gives no rise.
- 2026-12-26: stated that backward Euler's own first-order error in the peak time "has the same sign" as the sampling error. The two can have opposite signs: at the step of the Table III runs the refined peak time (9.73 <!-- claim: table3_t_peak_1.675e-02 --> s) is earlier than both the sampled one and the extrapolated one (9.76 <!-- claim: t_peak_dt_richardson_s --> s).
- 2026-12-26: advised for another pressure "at another `p_tot`, divide it by the pressure in atm". Dividing `SB_COEF` alone gives the same answer at every pressure; the rates need rewriting for that pressure as well (see Reuse in the notebook).
- 2026-12-26: gave a list of what to change for another system that left out the catalyst area per reactor volume `OhCavendish.a_pt`. It multiplies the rates per cm² of platinum and moves the temperature rise strongly.
- 2026-12-26: stated "An ignition front sweeping down a monolith channel". With the 600 <!-- claim: stated_T_g_in_case1_K --> K exhaust of case 1 the front starts near the outlet and walks upstream to the inlet.
- 2026-12-26: stated "the wall temperature goes *up* by 241 °C in the paper (236 °C here) before it comes down" and "The wall gets 236 K hotter". The upstream part of the wall cools; it is the hottest point, farther downstream, that gets 241 <!-- claim: paper_temperature_rise_K --> °C above the starting temperature in the paper (236 <!-- claim: temperature_rise_K --> °C here).
- 2026-12-26: stated that without bounds full Newton steps take the first step of case 2 to an unphysical root, and that `bounds=` "is the only guard the solve needs". They do so on some grids and time steps only, and `bounds=` is the guard used here.
- 2026-12-23: stated that sudden cooling makes the wall of a hot converter go up by
  241 °C. The 241 °C belong to the fuel-rich exhaust of case 2 and a wall at 750 <!-- claim: stated_T_s0_case2_K --> K; with the exhaust of the
  cold start the same cooling raises the hottest point by less than 10 <!-- claim: case2_case1_gas_rise_K --> °C.
- 2026-12-23: stated that the mean molar mass enters only through the gas density,
  and that the Table III residual most plausibly comes from one of four other
  quantities. The molar mass sets the molar flow of fuel, and most of the residual
  goes with it.
- 2026-12-23: stated that the paper contains no experimental data of any kind. It
  reports no measured converter response, but the case-2 exhaust composition and
  the calibration of the rates rest on measurements.
- 2026-12-23: stated that the light-off time has nothing in the paper to be compared
  with. The paper's Figure 4 gives it: 47.1 <!-- claim: paper_fig4_lightoff_CO_s --> s as read,
  47.1 <!-- claim: lightoff_CO_s --> s here on 80 cells and 46.7 <!-- claim: lightoff_richardson_s --> s extrapolated in grid and time step.
- 2026-12-23: stated that the hot spot walks back to the inlet over four minutes. It
  takes a little over two.
- 2026-12-23: stated that the second half of the paper asks why converters melt during
  a deceleration. It computes how hot the wall becomes, and finds the rise too small
  to melt the monolith.
- 2026-12-23: the reuse advice was to change three things and nothing else. That list
  left out the density of the substrate, the diffusivities, the molar mass, the heat
  capacity and conductivity of the gas, the pressure, and the film-transfer inputs.
- 2026-10-30: stated that the species balance closes to 3.7e-8 and the energy
  balance to 1.3e-11 of the heat released; the run gives
  5.3e-9 <!-- claim: species_balance_closure --> and
  3.0e-12 <!-- claim: energy_balance_abs_closure -->, both set by the Newton
  tolerance.
- 2026-10-30: stated that a species balance written on the last cell instead of
  the outlet face closes to 1 % instead of 1e-12. With the zero-gradient outlet
  the old page used, the last-cell balance misses by
  0.8 <!-- claim: zero_gradient_species_closure_cell --> of the smallest species
  flux fed (face and last cell differ by up to
  3e-3 <!-- claim: zero_gradient_face_cell_gap --> of the feed), and the face
  balance closes below 1e-7 <!-- claim: species_balance_closure -->, not to 1e-12.
- 2026-10-30: stated that without the two-sided scaling the first sparse solve
  returns "matrix is exactly singular", and that an undamped Newton step from the
  initial guess overshoots into negative temperature. With the bounds, unscaled
  and undamped steps both converge; what the bounds prevent is a converged root
  with negative mole fractions, not a negative temperature.
- 2026-10-30: stated that with the zero-gradient outlet the face value differs
  from the last cell centre by 3 parts in 10^4. Over the first minute of case 1
  the largest difference is 4.2e-5 <!-- claim: zero_gradient_face_cell_gap_abs -->
  in a mole fraction, which is 3e-3 <!-- claim: zero_gradient_face_cell_gap -->
  of that species' feed.
- 2026-10-30: stated that the Jacobian is not approximated, the exact pointwise
  block Jacobian; `NumJac` builds the pointwise blocks by finite differences (the
  constant operators are analytic), so the sparse structure is complete but the
  pointwise entries are differenced.
- 2026-10-30: stated that the twelve fields span eleven orders of magnitude; they
  span 7 <!-- claim: state_span_decades --> decades.
- 2026-10-30: `meta.yaml` called the refinement study fifteen runs; it is eleven.
- 2026-10-30: this README said the page was in progress and staged in
  `queue_cases/`; it is published.
