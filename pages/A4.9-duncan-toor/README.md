# A4.9: Duncan-Toor ternary gas diffusion

**When three gases interdiffuse, one of them can flow against its own gradient. In
the closed two-bulb cell of Duncan and Toor (hydrogen, nitrogen and carbon dioxide
at 35.2 °C and 1 atm) the measured nitrogen difference between the bulbs shrinks to
zero and then grows the other way, which a Fick law for nitrogen with a positive
diffusivity cannot give.** The Maxwell–Stefan equations do give it with constants from
binary measurements, nothing fitted: their mean deviation from the measured mole
fractions after the start is 0.70 % <!-- claim: mean_abs_dev_after_t0 --> (absolute). Scalar Wilke diffusivities from the
same constants give the crossing too when a correction flux makes the fluxes sum to
zero, but then the mean error in the nitrogen difference over the start and the four
later sampling times is 2.7 % <!-- claim: wilke_correction_flux_dev --> (absolute), against
1.4 % <!-- claim: ms_n2_dev --> for Maxwell–Stefan.

- **Structures:** `S3` (1D steady BVP), `S9` (implicit multicomponent flux)
- **Reference:** Duncan & Toor (1962), AIChE J 8(1) 38-41, doi:10.1002/aic.690080112
- **Runtime:** about 100 s (`meta.yaml` `runtime_seconds`)

## Agreement

0.56 % <!-- claim: mean_abs_deviation --> mean absolute deviation in mole
fraction on the 30 <!-- claim: n_points --> digitised points, largest 1.79 % <!-- claim: max_abs_deviation -->,
nothing fitted. The t = 0 rows among them are the model's input: over the
24 <!-- claim: n_points_after_t0 --> points after t = 0 the mean is
0.70 % <!-- claim: mean_abs_dev_after_t0 -->, where the paper reports
0.7 % <!-- claim: paper_dev_these_runs --> for its own predictions of these runs.

Point O (osmotic diffusion) at 0.96 <!-- claim: point_o_time_h --> h and the
diffusion barrier at 7.50 <!-- claim: barrier_time_h --> h: roots of the N2
difference and of the N2 flux on the time-exact `solve_ivp` route. At the barrier
the N2 difference is 2.0 <!-- claim: n2_extreme_ratio --> times its initial value,
with the opposite sign. The measured difference is still largest at the last
sample, so the barrier and the return after it are the model's. The paper's Figure 3,
for runs that start with equal nitrogen, does show the measured difference falling
again.

## The comparison with the data is the only check on the constants, and a coarse one

It exposes a lost decade in any of the three diffusivities and 61.8 for 16.8 in
D(N2-CO2), which more than double the mean deviation. It does not expose every digit
swap, nor an error of about ten percent: 3 <!-- claim: n_wrong_readings_fit_better --> wrong
readings have a slightly lower mean deviation than the values of the paper. They are 93.3 for 83.3 in
D(H2-N2), 15.8 for 16.8 in D(N2-CO2), and the geometric (L/A) in place of the effective
one (values in the notebook). A fourth, 86.0 for 68.0 in D(H2-CO2), has nearly
the same mean deviation. All four are ties: the differences are at most 0.03 mole %, and
these data do not decide between them and the paper's values. The constants
rest on the reading of the paper.

Flux uniformity along the capillary (below 1e-12 <!-- claim: flux_nonuniformity -->)
and the closed-cell mole balance (below 1e-13 <!-- claim: mole_balance_error -->)
are one algebraic identity: the capillary solve drives `div(N)` to the Newton
tolerance with `construct_div(nu=0)`, which on a Cartesian grid is the flux
difference between faces, and a uniform flux makes the two bulb updates cancel.
Neither can see a wrong constant. The notebook's break table perturbs the
three pair diffusivities, the effective (L/A) and the volume of bulb 2 by a digit
swap or a lost decade: every row moves the data
comparison, the regime times or both, and none lifts the flux non-uniformity
above 1e-10 (6 <!-- claim: n_injections_flux_within_bound --> rows). They are kept, labelled structural, because they show an unconverged
capillary solve and a wrong `nu` directly.

## Numerical error

Grid: refined on the time-exact route over `n_z` 10 to 160, observed orders
at least 1.8 <!-- claim: grid_observed_order --> and at most 2.2 <!-- claim: grid_observed_order -->, spatial error at the
production `n_z = 40` of 1.6e-6 <!-- claim: grid_error_nz40 --> in mole
fraction. Time: backward Euler over `n_steps` 100 to 800, observed orders
at least 0.9 <!-- claim: timestep_observed_order --> and at most 1.1 <!-- claim: timestep_observed_order -->, time error at the
production 400 steps of 3.0e-4 <!-- claim: timestep_error_ns400 --> against
`solve_ivp` on the same grid. Time dominates, 183 <!-- claim: time_over_grid_error_ratio -->
times the spatial error; the mean
model-vs-data deviation is 3.5e3 <!-- claim: dev_over_grid_error --> times the
spatial error.

## What pymrm adds

The discretisation: constant `construct_grad` and `construct_div` operators with
the bulb compositions entering through `shapes_d`, a `NumJac` Jacobian for the
implicit Maxwell-Stefan flux and a checked `newton` solve. The composition-dependent
Maxwell-Stefan solution itself is in the paper, which solved it by Newton iteration;
the page repeats it.

- Without a net flux, a scalar law with a positive diffusivity cannot move a species at
  zero gradient or against its own gradient. This holds for a species that carries the law itself. It does
  not hold for a species taken by difference, nor when a correction flux is added to all
  species. With Wilke diffusivities the mean error in the N2 difference (mole %) is
  9.1 % <!-- claim: fick_n2_dev --> when nitrogen has its own law,
  3.4 % <!-- claim: wilke_n2_by_difference_dev --> with nitrogen by difference,
  2.7 % <!-- claim: wilke_correction_flux_dev --> with a correction flux and
  1.4 % <!-- claim: ms_n2_dev --> for Maxwell-Stefan.
- The error of the correction-flux form belongs to Wilke's diffusivities, not to that
  form. With constant diffusivities, zero for nitrogen and the other two fitted to these
  same points, it has a mean deviation of 0.37 % <!-- claim: fitted_scalar_mean_dev -->
  over all points, below the Maxwell-Stefan prediction. A Fick law for nitrogen itself
  fails with any positive diffusivity; with zero the correction flux alone carries
  nitrogen. The data do not fix the value for nitrogen (the notebook prints a second fit
  with 5e-6 m2/s). These constants hold for these runs only: with exactly zero no nitrogen
  could enter a bulb that starts without it, as it does in the paper's Figure 4. What
  Maxwell-Stefan offers here is a prediction from binary data; the four runs do not rule
  out a fitted scalar form.
- Against the linearisation with [B] frozen at the mean composition (Taylor and Krishna
  1993, Example 5.4.1; the paper makes a similar comparison, with Toor's 1957 approximate solution, in its Figure 3) the N2 difference
  changes by up to 5.0 % <!-- claim: toor_dev_frac --> of its value at the barrier. The
  data do not distinguish the two. The composition dependence of [B] is the whole gap:
  with every pair diffusivity equal, so that [B] is constant, the closed form and the
  time-exact route agree to below 1e-10 <!-- claim: toor_gap_equal_d -->.

## Data

Digitised from Figure 2 by programmatic marker extraction, checked by closure,
monotonicity and the closed-cell exchange balance (closure and the balance were also
used to assign the markers). Two pairs of markers touch or overlap and were read one by
one. See `data/duncan-toor-1962-run1.meta.yaml` for the method and its limits.

All model parameters were checked against the paper text. The paper uses an
*effective* (L/A) measured from binary runs, not the geometric value; the
notebook prints both.

## Corrections

- 2026-12-26: "Two markers of the figure overlap another series and could not be separated". Both pairs of
  markers can be read: at 2 h they touch, at 12 h they overlap. They were read one by one, and the two rows that
  held the mean of two merged markers (hydrogen in bulb 1 at 2 h and at 12 h) were corrected. The dataset has
  30 <!-- claim: n_points --> rows, 24 <!-- claim: n_points_after_t0 --> of them after t = 0. The mean deviation is
  0.56 % <!-- claim: mean_abs_deviation --> over all rows, where the old text said "0.59 %" on "the 28" rows, and
  0.70 % <!-- claim: mean_abs_dev_after_t0 --> after t = 0, where it said "0.75 %" on "over the 22" rows. The fitted
  scalar form has 0.37 % <!-- claim: fitted_scalar_mean_dev --> over all points, not "0.39 %", and the model-vs-data
  deviation is 3.5e3 <!-- claim: dev_over_grid_error --> times the spatial error, not "3.6e3".
- 2026-12-26: "4 wrong readings fit slightly better than the values of the paper", "one of them 86.0 for
  68.0 in a diffusivity". With the corrected rows 3 <!-- claim: n_wrong_readings_fit_better --> have a
  slightly lower mean deviation, and the fourth, 86.0 for 68.0 in D(H2-CO2), nearly the same. All four are ties:
  these data do not decide between them and the paper's values.
- 2026-12-26: reuse advice "any page tagged `struct:S9` can use the same pattern". The flux of `TwoBulbCell`
  has a zero sum of fluxes built in, and `S9` also covers the Stefan tube (`A4.8`) and the dusty gas model (`A4.3`).
  The core serves an ideal gas without a net flux; with a net flux a term $x_i N_t$ is added to the flux and one more
  condition finds $N_t$.
- 2026-12-26: "$[B]$ depends on composition, so the flux of each species depends on the gradients of all of them".
  The coupling comes from the off-diagonal terms of $[B]$. The reversal of nitrogen is also there with $[B]$ frozen
  at the mean composition (printed in the notebook).
- 2026-12-26: "The fit sets the diffusivity of nitrogen to zero", of a fit of three constants. The fit does not fix
  the value for nitrogen: a second fit with 5e-6 m2/s has nearly the same mean deviation. The page sets it to zero and
  fits the other two.
- 2026-12-26: "they catch what nothing else here catches". The structural pair shows an unconverged capillary
  solve and a wrong `nu` directly; the page does not show that no other check responds to them.
- 2026-12-26: "`B1.11` multicomponent pellet" as a related page. The gallery has no such page; the entry is removed.
- 2026-12-26: the provenance sidecar gave one exchange balance per species without its time: 12 h for carbon dioxide
  and nitrogen, 4 h for hydrogen. At 1 h the mismatch is larger. The notebook now prints the largest mismatch over all species and times, and the closure statistics
  of the corrected rows.
- 2026-12-26: "validated by three independent checks". Closure and the exchange balance were also used to assign the
  markers, so they are not independent of that; only monotonicity was not used.
- 2026-12-26: "the $n$ fluxes are independent" for a porous medium. At uniform pressure the fluxes obey Graham's law,
  $\sum_i \sqrt{M_i}\,N_i = 0$, and do not sum to zero.
- 2026-12-26: "Keep the flux-uniformity and mole-balance checks only as what they are". With a reaction in the
  capillary the flux changes along it and both checks fail although the solve has converged.
- 2026-12-26: reuse advice "`LENGTH`, `VOL_1`, `VOL_2`, `LA_EFF`" for another cell. Only $(L/A)$ acts on the mole
  fractions; `LENGTH` alone changes only the capillary volume.
- 2026-12-26: "because a residual concentration gradient exists inside the bulbs, so the effective diffusion path is
  longer than the capillary". The paper says that the effective length differs from the geometric one if
  some concentration gradient exists in the bulbs (p. 40). It does not say that the path is longer for that reason.
  The page also gives the three values of its Table 1.
- 2026-12-26: "built the cleanest possible demonstration" and "That crossing is the point of the experiment". The
  paper states its object as a more stringent test of the Maxwell-Stefan equations where they differ most from binary
  diffusion; the crossing is point O. The figure title "Nitrogen: four regimes in one experiment" is replaced: the
  sampling times show the reversal, the model also a barrier.

- 2026-12-23: "against Toor's linearisation, resolving the composition dependence of
  [B]" was listed as an addition of the page, and the notebook said "The original
  analysis froze $[B]$". The paper solves the composition-dependent equations by Newton
  iteration, draws that solution in Figure 2 and compares it with Toor's approximate
  solution in Figure 3.
- 2026-12-23: "Fick with Wilke effective diffusivities, which cannot cross zero". Only a
  Fick law for nitrogen itself cannot. With nitrogen by difference or with a correction
  flux the same diffusivities give a crossing and a maximum, with errors in the N2
  difference of 3.4 % <!-- claim: wilke_n2_by_difference_dev --> and
  2.7 % <!-- claim: wilke_correction_flux_dev --> (mole %).
- 2026-12-23: "The notebook's break table perturbs each of the five transcribed constants
  by one digit", and the data comparison was called the guard on them. D(H2-CO2) was not
  perturbed, and the rows are digit swaps and lost decades. The comparison does not expose
  errors of about ten percent:
  3 <!-- claim: n_wrong_readings_fit_better --> wrong readings fit slightly better than
  the values of the paper.
- 2026-12-23: reuse advice "add Knudsen terms to $[B]$: this becomes the dusty gas model" and
  "add a source term to the residual". The dusty gas model needs all n fluxes, which do not
  sum to zero; a source term is right only for a reaction that keeps the number of moles.
- 2026-12-23: the nitrogen trajectory of the data was said to show all five steps, with the
  barrier and the return. The data show the reversal; in these four runs the nitrogen
  difference is still largest at the last sample, and the barrier and the return are the
  model's.
- 2026-12-23: the deviation was set beside the 0.45 mole % of the paper, which is for all its
  ternary runs. For these four runs the paper reports 0.7 % <!-- claim: paper_dev_these_runs -->.
- 2026-12-23: "stop dead while that gradient is at its largest" was described as coming after
  the reversal of the flux. The stop is where the flux changes sign.
- 2026-12-23: reuse advice "multiply $[B]^{-1}$ by the thermodynamic factor" gave no order, and the
  helpers for three species were not named. The order is [B]^-1 [Gamma].
- 2026-11-19: "Point O (osmotic diffusion) at 0.96 h, diffusion barrier at 7.52 h."
  The barrier is at 7.50 <!-- claim: barrier_time_h --> h, the root of the N2
  flux on the time-exact route; the old value was the backward-Euler step with
  the largest N2 difference.
- 2026-11-19: "composition dependence of [B] along the capillary (5.5% of the peak N2 separation)"
  The gap is 5.0 % <!-- claim: toor_dev_frac --> of the N2 difference at the
  barrier, measured against the time-exact route; the old value compared Toor's
  closed form with the backward-Euler trajectory and so included its time error.
- 2026-11-19: "building a difference three times larger than it started with"
  The N2 difference at the barrier is 2.0 <!-- claim: n2_extreme_ratio --> times
  the initial one in size; the largest measured is at least 2.2 <!-- claim: exp_n2_diff_ratio -->
  and at most 2.3 <!-- claim: exp_n2_diff_ratio --> times.
