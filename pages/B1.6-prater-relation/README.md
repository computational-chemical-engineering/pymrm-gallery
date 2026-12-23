# B1.6: The Prater relation

**Inside a catalyst particle at steady state, with one reaction, constant properties
and the same concentration and temperature all over its surface, the temperature is a
linear function of the reactant concentration, whatever the rate law and the shape. An
exothermic particle can therefore never be hotter than its surface by more than
$(-\Delta H)D_ec_s/\lambda$, the Prater maximum. The relation needs the values at the
surface: with bulk-gas values it fails when the external film resists mass and heat
transfer unequally (film Biot numbers $Bi_m \neq Bi_h$). During a start-up it fails
unless heat and mass diffuse equally fast ($Le = 1$): in one start-up on this page, a
sphere that ignites at $Le = 10$, the temperature rise exceeds seven times the Prater
maximum. That sphere's pores hold enough reactant to heat it by its own absolute
surface temperature (`Le beta = 1`); a gas at atmospheric pressure holds enough for
only a few kelvin.**

    lambda (T - T_s) = (-dH) D_e (c_s - c)

The page proves the relation, confirms it on two-field solves, shows by injected
defects what that confirmation can and cannot detect, and measures the two failures.

- **Structures:** `S3` (1D steady BVP)
- **Sources:** Weisz & Hicks (1962) Chem Eng Sci 17(4) 265-275,
  doi:10.1016/0009-2509(62)85005-2, **the paper actually read**: eqs. (4), (5),
  (7) and (8) transcribed from a 600 dpi render of journal page 266.
  Prater (1958) Chem Eng Sci 8(3-4) 284-286,
  doi:10.1016/0009-2509(58)85035-6, **the origin of the result, not consulted**;
  no copy is on disk and none is open access, so it is cited as Weisz & Hicks
  cite it. Hatfield & Aris (1969) Chem Eng Sci 24(8) 1213-1222 and Carberry (1966)
  Ind Eng Chem 58(10) 40-53 are cited as given by Chandra et al. (2020) Chem Eng J
  385, 123641, doi:10.1016/j.cej.2019.123641.
- **Runtime:** about 120 s

## Results

The identity is proved symbolically for an arbitrary rate function and an
arbitrary geometry index, then measured as
`eps = max|(theta-1) - beta(1-y)| / |beta|` on solutions of the **two-field**
system, in which the relation is never substituted.

| check | result | can it fail? |
|---|---|---|
| 324 pymrm solves (3 geometries x 3 rate laws x gamma 10-30 x beta -0.4 to +0.6) | worst `eps` below 1e-10 <!-- claim: sweep_worst_identity_violation --> | only for one class of defect, see below |
| backward error of those solves | below 1e-12 <!-- claim: sweep_worst_backward_error --> | yes; this is what says they converged |
| pymrm vs an independent `scipy.solve_bvp` collocation, y(u) | 1.0e-6 <!-- claim: pymrm_vs_collocation_profile_n800 --> at 800 cells, second order | **yes** |
| pymrm eta vs the shooting reference of `B1.1`, which discretises nothing, at the same phi | 2.0e-6 <!-- claim: vs_shooting_reference_n800 --> at 800 cells, second order | **yes** |
| beta recovered from the solution vs `B1.5`'s beta = 0.6 | below 1e-8 <!-- claim: beta_recovered_vs_0p6 --> | no: the identity restated; a convention check |
| two-field vs the reduced equation `B1.1`/`B1.5` solves | below 1e-10 <!-- claim: two_field_vs_reduced_max_dy --> in y | no: guaranteed by the identity; an implementation check |

**What `eps` is worth.** The identity is linear and one `construct_div` serves
both fields, so `w = theta + beta*y` is a closed linear subsystem: `eps` is a
floating-point measurement, and its size carries no information about the
discretisation or the solve. The page establishes that by injecting defects on
one case of the sweep (sphere, phi = 2, beta = 0.3, gamma = 20) and reading
three numbers each time: `eps`, the effectiveness factor and the backward
error. A sign error, a scale error and a rate evaluated at the wrong state in
the heat source, and a film on the temperature field only, lift `eps` from
round-off to the size of the defect; a heat source scaled by 1 + delta gives
`eps = delta (1 - y_min)` exactly. A Newton iterate stopped after one step (with
more reactant at the centre than at the surface), the wrong geometry index and a
3-cell grid leave `eps` at round-off (below 1e-10 <!-- claim: blind_rows_max_identity_violation -->
for all three); the effectiveness factor and the backward error catch those. The break table in the notebook prints every row.

**Which steady state.** Where several steady states exist, the solve lands on
the least-ignited one, the state a start-up from surface conditions reaches.
27 <!-- claim: sweep_cases_several_states --> of the sweep cases with beta > 0
have a second steady state, and the solve is on the less ignited one in
27 <!-- claim: sweep_several_states_page_lowest --> of them. At phi = 0.4 (sphere,
beta = 0.6, gamma = 20) that is eta
1.159 <!-- claim: phi04_eta_page --> against
44.5 <!-- claim: phi04_eta_upper --> on the upper branch, and the state equals a
resolved Le = 1 start-up to below 1e-8 <!-- claim: phi04_state_vs_startup -->.

## Where it breaks

**A film with unequal Biot numbers.** The interior relation survives, referenced
to the *surface*. The bulk-referenced form, the one usually written down, is wrong
by `beta (1-y_s) (Bi_m/Bi_h - 1)`, uniformly in position, for a slab, a long
cylinder or a sphere in a film that is the same all round (phi = 3, beta = 0.05, gamma = 20 below). That closed form is
derived on the page but is not new: the largest temperature rise above
the bulk that follows from it, `beta max(1, Bi_m/Bi_h)`, is the bound of Hatfield &
Aris (1969), as reported by Chandra et al. (2020), eqs. 50 and 51. The numerics match it to
round-off, but that match is forced (both steps of the derivation hold in the
discrete system, and an 8-cell grid matches it as well), so it confirms the
algebra, not the solve. The content is the magnitudes: at Bi_m = 100, Bi_h = 10
the bulk form is off by 0.258 <!-- claim: film_bulk_eps_bim100_bih10 --> of beta
and 24.2 % <!-- claim: film_external_share_bih10 --> of the temperature rise sits
in the film; at Bi_h = 3 the pellet ignites and
99.8 % <!-- claim: film_external_share_bih3 --> of it does, with the surface concentration
down to 0.0711 <!-- claim: film_ignited_y_s --> of the bulk value. The reaction
then sits in a thin layer, so the cells are clustered at the surface.

On a particle whose surface is not uniform, unequal Biot numbers make the relation fail
inside as well. On a long square prism with the same Bi_m = 100 and Bi_h = 10 the bulk form is off by
0.357 <!-- claim: prism_bulk_eps_midface --> of beta at the middle of a face and by
0.114 <!-- claim: prism_bulk_eps_edge --> at the edge; with Bi_m = Bi_h it is exact
there too.

**A transient.** The relation is a linear invariant of the time-dependent system
exactly when `Le = 1`, provided the initial state satisfies it. The control stays
at round-off over the whole transient; away from it, at phi = 1, beta = 0.2 and
gamma = 20, the violation peaks at 0.252 <!-- claim: transient_worst_violation -->
of beta at Le = 10, 0.124 <!-- claim: transient_peak_Le0p1 --> at Le = 0.1 and
0.146 <!-- claim: transient_peak_Le0p01 --> at Le = 0.01, early in the start-up,
and decays to zero at steady state. These peaks are not a bound: they grew with
phi in every run on the page. At phi = 3 and Le = 0.01 the peak is
0.752 <!-- claim: transient_peak_Le0p01_phi3 --> of beta, more than the isothermal
depletion `1 - phi/sinh(phi)` of the centre; at phi = 2, beta = 0.1 and Le = 10
the pellet ignites and the peak is 7.66 <!-- claim: transient_peak_Le10_phi2 -->
times beta, a temperature rise far above the Prater maximum. The phi = 1 peaks
come from variable-step BDF2 taken to its limit in the step, checked against
`solve_ivp` on the same semi-discrete system.

## Data

**Provenance tier 6: not experimental, and this is a proof plus numerical
confirmation, not validation against measurement.** Neither source reports
measurements: Weisz & Hicks (1962) is computational and Prater (1958) is a
theoretical note. No dataset is shipped and nothing is digitised.

## A note on the source

Weisz & Hicks print two expressions for beta in their eq. (8) that carry
**opposite signs**: `c_0 H D / (K T_0)` and `(dT/T_0)_max`, which eq. (7) at
c -> 0 makes negatives of one another. The page prints both alternatives and shows
which one the paper's own rate expression, its stated sign convention (beta from
0 to +0.8 exothermic) and its eta > 1 result all select, rather than repairing it
by inference.

The scan's text layer is unusable for equations: eq. (7) OCRs as
`AT = T - To = - F` and `[grad ~1,~~`. Render journal page 266 at 600 dpi.

## Corrections

- 2026-12-23: said that in a transient the relation "is violated by up to 0.252 of
  beta". That is the peak at Le = 10 for phi = 1 and beta = 0.2, not a bound: at
  phi = 2 and beta = 0.1 it is 7.66 <!-- claim: transient_peak_Le10_phi2 --> times
  beta. Also said "exactly when `Le = 1`, and only then": the initial state must
  satisfy the relation too.
- 2026-12-23: said of zero-order kinetics that "above a threshold a dead core forms
  and no steady state exists to test". The steady state with a dead core exists and
  the identity holds in it, to below 1e-10 <!-- claim: dead_core_identity_violation -->,
  with the core at 1.000 <!-- claim: dead_core_centre_rise --> of the Prater maximum;
  only a rate that does not stop at y = 0 has no solution with y >= 0.
- 2026-12-23: gave "99.6 % of the temperature rise sitting outside the pellet" for
  the ignited film case (Bi_m = 100, Bi_h = 3), from a uniform grid that did not
  resolve its reaction layer. The converged share is
  99.8 % <!-- claim: film_external_share_bih3 -->, and the surface concentration is
  0.0711 <!-- claim: film_ignited_y_s -->; the notebook printed a value more
  than half as large again.
- 2026-12-23: said that with several reactions there is "one relation per
  independent reaction extent". There is one relation, with one term per
  independent reaction. A reversible reaction needs no change.
- 2026-12-23: said of an external film that the interior relation survives when
  referenced to the surface, without a condition on the shape. That holds for a slab, a
  long cylinder and a sphere. On a square prism with Bi_m = 100 and Bi_h = 10 the
  error in bulk values runs from 0.114 <!-- claim: prism_bulk_eps_edge --> to
  0.357 <!-- claim: prism_bulk_eps_midface --> of beta over the surface, so no single
  pair of surface values repairs it.
- 2026-12-23: presented the closed form of the film error as derived here and its size
  as new. The largest temperature rise that follows from it,
  `beta max(1, Bi_m/Bi_h)`, is the bound of Hatfield & Aris (1969), as reported by
  Chandra et al. (2020).
- 2026-12-23: the Reuse table said that a callable `nu` is all another geometry needs.
  `eta` also needs the factor `nu + 1` replaced by the surface area over the volume.
- 2026-12-23: called the Weisz-Prater criterion the observable counterpart of beta. It
  is that of phi squared.
- 2026-12-23: said that a strongly exothermic oxidation can hold 320 K inside a
  millimetre of catalyst. The row behind it had twice the product of
  diffusivity and concentration that Weisz & Hicks use for their upper limit. With
  their product it is 160 K <!-- claim: beta_table_max_dT_K -->, and the particle
  size does not enter.
- 2026-11-01: said pymrm's effectiveness factor agrees with `B1.1`'s shooting
  reference to 3.9e-05 at n_u = 800, at observed order 2.11, compared "at equal
  centre concentration, ... so no interpolation enters it". The pymrm value used as
  the centre concentration was the first cell's, half a cell from the centre. On
  the ignited state (phi = 0.8, a nearly depleted centre) eta is so sensitive to
  it that this offset set the number, and the reference's absolute tolerance
  (1e-12) was the size of the centre value itself. Compared at the same phi, the
  agreement is 2.0e-6 <!-- claim: vs_shooting_reference_n800 --> at 800 cells,
  at second order.
- 2026-11-01: said the sweep reaches "depletion to y = 1.6e-195" (its notebook
  printed 4.27e-230 for the same quantity). A centre concentration that far
  below the surface value is below what the solve resolves: Newton judges each
  field against its largest value, which is 1. The page no longer quotes it.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        the two-field pellet, the transient march, the reduced equation,
                the collocation and shooting routes
test_model.py   fast checks of model.py and one stored claim
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
```
