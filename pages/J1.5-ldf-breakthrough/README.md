# J1.5: The linear driving force: Glueckauf's 15 holds for a gradual surface change, not for a step

**Many adsorption models replace diffusion inside a particle by a single rate,
`15 D/r²` times the difference between the surface loading and the mean loading: the
linear driving force (LDF), with `D` the diffusivity in the particle and `r` its radius.
The 15 holds when the surface loading changes gradually: for a sphere with constant `D`
whose surface loading rises linearly over a time `r²/D`, the mean loading is wrong by at
most 0.0082 <!-- claim: ramp_worst_err_T1 --> of the rise. After a sudden step it is wrong
by up to 0.170 <!-- claim: ldf_worst_abs_err --> of the step, because the coefficient the
sphere needs starts far above 15 and ends at 9.87 <!-- claim: long_time_decay_constant -->.
That error is the same for a small step close to equilibrium, because the problem is
linear. The page solves one sphere, not a column, so it gives no break-through curve.**

- **Structures:** `S3` (1-D BVP), `S4` (1-D transient PDE)
- **Reference:** Glueckauf (1955), Trans. Faraday Soc. 51 1540–1551,
  doi:10.1039/TF9555101540
- **Runtime:** ~12 s

## Agreement

pymrm's sphere matches the Crank series (summed to a measured relative tail
below 1e-15 <!-- claim: series_tail_bound -->) to **2.6e-3** <!-- claim: solver_worst_rel_err -->
at worst across `τ = 0.001` to `0.5`, and to 6.5e-5 <!-- claim: solver_rel_err_n400 -->
at `τ = 0.05` on 400 cells. At the worst time 97 % <!-- claim: time_error_share_tau1e3 -->
of the error is the backward-Euler step, not the grid (the spatial part is 7.5e-5 <!-- claim: spatial_err_tau1e3 -->);
refinement of the grid alone converges at second order (the observed order departs from 2 by
below 0.2 <!-- claim: grid_order_worst_dev -->) and of the step at first order (it departs from 1
by below 0.1 <!-- claim: time_order_worst_dev -->).

## Where 15 comes from

Assume a parabolic profile `q = a + b(r'/r)²`. Then `q* − q̄ = (2/5)b` while the
surface flux gives `dq̄/dt = 6Db/r²`; eliminating `b` leaves exactly `15 D/r²`.
In a geometry with index `ν` the same argument gives `(ν+1)(ν+3)`: 15, 8 and 3.

Glueckauf himself obtains 15 in another way, from a series expansion for a slowly
changing surface concentration (his Eqs. 9, 10 and 3a). A surface that rises linearly in
time gives this limit: the coefficient settles at 15.00 <!-- claim: k_eff_ramp --> and the
profile becomes the parabola (largest gap below 1e-3 <!-- claim: ramp_parabola_gap --> of
`q* − q̄`). After a step the surface no longer changes and the coefficient settles at π²
instead. So 15 is good when the surface changes slowly compared with `r²/D`, as in a broad
front, and not at the end of a step uptake, where the difference between surface and mean is
small too but the surface stands still while the mean still changes.

## What the page shows

The coefficient the LDF *would need* at each instant after a step (Glueckauf plots the
same ratio against the loading, in his Fig. 4 also for the step, as the limit `k/ε = ∞`),

```
k_eff(τ) = (dq̄/dτ) / (q* − q̄)
```

computed in closed form from the series. It is not flat:

| regime | behaviour |
|---|---|
| `τ → 0` | diverges as `3/√(πτ)`: uptake grows as a square root, and no exponential can follow that |
| `τ = 0.0217` <!-- claim: k_eff_equals_15_tau --> | passes through **15**, particle 43 % <!-- claim: uptake_at_k_eff_15 --> loaded |
| `τ → ∞` | settles on **π² = 9.87** <!-- claim: long_time_decay_constant --> |

After a step, 15 is exact at one instant in the sense that the surface gradient equals that of
the parabola with the same mean. It does not mean the profile is parabolic there:
that parabola's gap to the real profile, largest at the centre, is 0.42 <!-- claim: profile_gap_at_k_eff_15 -->
while the real centre is still empty. The LDF with 15 under-predicts the uptake
after a step by 0.170 <!-- claim: ldf_worst_abs_err --> at worst, at `τ = 0.0118` <!-- claim: ldf_worst_abs_err_tau -->,
crosses the exact curve at `τ = 0.094` <!-- claim: ldf_crossing_tau -->, and
over-predicts by 0.036 <!-- claim: ldf_over_prediction_max --> at worst.

## When to use the shortcut

- The surface changes over a time long compared with `r²/D` (a broad front, a linear or
  mildly curved isotherm): 15 is the right constant.
- The surface jumps: the errors of the step apply in full, also for a small step. A
  diffusivity read with the 15 from the half-uptake time of a step comes out at
  1.51 <!-- claim: half_uptake_D_ratio --> times the true value.
- Repeated steps can be worse: a pulse of length 0.166 <!-- claim: pulse_length --> `r²/D`
  gives an error of up to 0.206 <!-- claim: pulse_worst_err --> of the pulse height. Solve the sphere there.
- A steep front in a column: Glueckauf finds the difference between the four rate
  expressions he compares in the break-through curve, except for irreversible exchange, "hardly big
  enough to warrant the use of equations more complex than" the LDF. The curves he
  shows for this (his Fig. 5, `K_d = 10`) belong to a front that travels with a constant shape,
  as in a long bed. In the middle of that front the LDF curve lies visibly below his
  near-theoretical one. In a short bed the front is still close to the jump at the inlet: solve
  the sphere there. Short means that the feed saturates the bed in a time well below `r²/D`.
  That time is the amount the particles of the bed take up at the feed concentration, divided by the amount fed per
  unit of time. It is not the residence time of the fluid. This page does not test a column.

## What pymrm adds

Nothing to the answer above, which comes from the closed form. The pymrm solve is
the inner problem of a coupled column, which has no closed form once the isotherm is
nonlinear or the diffusivity varies; the page measures its
discretisation (second order in space, first order in time, an exact flux balance
below 1e-12 <!-- claim: flux_balance_gap -->, a geometry index `nu`).

## Honest limits

Provenance tier 6: the reference is the analytic series, not measurement.
Glueckauf's Tables 3 to 5 give the exact rate and four approximations for a surface
concentration that approaches its final value as `1 − exp(−kt)`, not for the step solved here, so they are not used.

The page treats a prescribed surface concentration, a step or a linear rise. The
coupled case (structure `S8`), where the surface value tracks a bulk the particle is itself
depleting, is not solved here. `J1.8` solves such a column. `J1.7` has the linear column with
diffusion in spheres in closed form.

## Corrections

- 2027-01-02: sent the reader to `D1.4` for the coupling of the particle to a bed.
  That page uses an effectiveness factor in the bed, not a particle coupled to it.
  `J1.8` has the coupling. The advice to replace the surface condition by a flux was
  misleading too: without a film the surface loading stays prescribed, now by the bulk; with a
  film a film condition has the bulk value on its right-hand side.
- 2027-01-02: passed on Glueckauf's verdict on steep fronts without saying that the
  curves behind it belong to a front of constant shape. In a short bed the LDF lets the foot of the front through too early.
- 2027-01-02: advised "Fit the series" without its conditions, a constant surface concentration
  and no film, and the Reuse section did not say that `surface_flux` holds for a surface value of 1 only and that
  `r` is the half-thickness of a slab.
- 2027-01-02: called the rate equation "Glueckauf's shortcut". The paper credits it to
  Glueckauf and Coates; the constant 15 is from the paper.
- 2026-12-22: said that near equilibrium a particle "lives in the region where 15 is a
  good constant". After a step the coefficient near equilibrium is
  9.87 <!-- claim: long_time_decay_constant -->. The 15 belongs to a surface that changes
  slowly compared with `r²/D`; for a linear rise it is 15.00 <!-- claim: k_eff_ramp -->.
- 2026-12-22: gave as Glueckauf's conclusion that the LDF is "*not* adequate for steep
  fronts or nearly irreversible exchange". That is his finding for the rate of the particle.
  For the break-through curve of a column he finds the LDF sufficient except for irreversible
  exchange.
- 2026-12-22: advised the shortcut for "Near-equilibrium operation" and called a step from
  an empty particle "the harshest case". The problem is linear, so a small step near
  equilibrium has the same relative error, and a pulse gives
  0.206 <!-- claim: pulse_worst_err --> against 0.170 <!-- claim: ldf_worst_abs_err -->. What
  counts is how fast the surface changes compared with `r²/D`.
- 2026-12-22: said that "Glueckauf argued from tabulated comparisons at a handful of points"
  and that his Fig. 2 compares uptake curves "qualitatively". His Figs. 2 to 4 plot the
  coefficient `k_eff` itself: Fig. 2 for a diffuse front, Figs. 3 and 4 for the rise
  `1 − exp(−kt)`, and Fig. 4 also for the step (`k/ε = ∞`).
- 2026-12-22: said that the 15 "has been carried forward since 1955 largely without being
  re-examined". Its range of validity has been studied many times since, for example by
  Hills (1986) and by Sircar and Hufton (2000).
- 2026-12-22: called Glueckauf's Tables 3 to 5 a "tabulated approximation" to the series of
  this page. They are for another surface history, `1 − exp(−kt)`, and give the exact rate
  beside four approximations.
- 2026-11-03: said the volume weights "sum to one". They were the midpoint rule
  `3 r² Δr`, which does not (the page's break row for `weights_sum_gap` prints its
  gap). The weights are now the exact cell volumes and sum to one to round-off.
  With the exact volumes the 400-cell error at `τ = 0.05` is 6.5e-5 <!-- claim: solver_rel_err_n400 -->, not 6.6e-5.
- 2026-11-03: printed the LDF crossing as `τ = 0.0912`, `k_eff = 15` at `τ = 0.0219`
  and the worst under-prediction at `τ = 0.0119`, and said the particle is 44 % loaded
  there. Those were nodes of log-spaced grids. The roots are `τ = 0.0940` <!-- claim: ldf_crossing_tau -->,
  `0.0217` <!-- claim: k_eff_equals_15_tau --> (43 % <!-- claim: uptake_at_k_eff_15 -->
  loaded) and `0.0118` <!-- claim: ldf_worst_abs_err_tau -->.
- 2026-11-03: said 15 is "the best a constant can do near there because that is where
  the profile really is parabolic". At the instant `k_eff = 15` the profile is far
  from parabolic: the largest gap between it and the parabola with the same mean is
  0.42 <!-- claim: profile_gap_at_k_eff_15 --> at the centre, which is empty in the real
  profile. `k_eff = 15` means the surface gradient equals that parabola's.
- 2026-11-03: gave "max relative error 95.5 % for `τ < 0.01`" as an error range. It was
  the value at `τ = 10⁻⁴`, the first point of the scan; the shortfall tends to 100 %
  as `τ → 0`.
