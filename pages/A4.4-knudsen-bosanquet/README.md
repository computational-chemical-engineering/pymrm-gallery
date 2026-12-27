# A4.4: Knudsen diffusion and the Bosanquet relation

What happens when the pore is small enough that molecule–wall collisions
compete with molecule–molecule collisions, and where the Bosanquet
interpolation `1/D_eff = 1/D_K + 1/D_AB` is right.

**In short.** For a binary gas the Bosanquet formula is exact at every pore size only
when the two gases cross in equal and opposite molar fluxes. Otherwise its error is
largest when the wall resistance is negligible and, at a given composition, fades only
when the wall carries nearly all of the resistance. Against the dusty gas model without
viscous flow and with the pair diffusivity held at its surface value, it
overestimates the effectiveness factor of a spherical pellet in pure A with a fast
reaction `A -> 2B` (Thiele modulus of 30) by
26.96 % <!-- claim: bosanquet_eta_error_bulk --> when the wall resistance is
negligible, 14.12 % <!-- claim: bosanquet_eta_error_kn1 --> when the two resistances
are equal and 2.67 % <!-- claim: bosanquet_eta_error_kn10 --> when that of the wall is
ten times larger; with a tenth of A at the surface, the rest B, the first number
becomes 3.18 % <!-- claim: bosanquet_eta_error_bulk_xa10 -->. Between two faces
at equal pressure, or in a pellet with one reaction `A -> nu B`, use the formula when
`|rho - 1| x_A / (1 + Kn)` is below the error you accept (`rho` the moles of B crossing
per mole of A, `x_A` the largest mole fraction of A, `Kn` the wall resistance over the
molecular one); otherwise use the full binary relation.

**Source.** The dusty-gas relations on the page are read from **Krishna, R. &
Wesselingh, J. A. (1997)**, "The Maxwell–Stefan approach to mass transfer",
*Chemical Engineering Science* **52**(6) 861–911,
[doi:10.1016/S0009-2509(96)00458-7](https://doi.org/10.1016/S0009-2509(96)00458-7),
which prints the dusty gas model (eqs. 82–87), derives the Bosanquet formula as
its eq. (110), names it, and states the three conditions it needs. The equations
were read off 600 dpi renders of the printed page (the PDF text layer is an OCR
that renders eq. (86)'s prefactor as `c_t/RT` where the page prints `1/RT`).
Eq. (109) is printed with `nu_{1i}` in its first bracket, a misprint for the `nu_1`
of its last term; the derivation on the page confirms `nu_1`. The origins, Knudsen
(1909) and Bosanquet's 1944 British report BR-507, were **not consulted**. The full
binary relation and its integral across a slab are also eqs. (2) and (8) of Wakao &
Smith (1962), [doi:10.1016/0009-2509(62)87015-8](https://doi.org/10.1016/0009-2509(62)87015-8),
after Scott & Dullien and others; it and the Bosanquet formula are eqs. 3.4-8 and
3.4-9 of Froment, De Wilde & Bischoff (2011). The limit of a large Thiele modulus is
eq. (33) of Bischoff (1965), [doi:10.1002/aic.690110229](https://doi.org/10.1002/aic.690110229).
For the consequences for effectiveness factors the review points to Elnashaie &
Abasher (1993) and Reddy & Murty (1995), **not consulted**.

## Headline

1. **The error written out.**
   `D_Bos/D_1 = 1 + (rho - 1) x_1 / (1 + Kn)`, the ratio of two known relations,
   checked symbolically against the review's eqs. (82), (109) and (110) with 0 <!-- claim: symbolic_nonzero_residuals -->
   nonzero residuals, where `rho` is the flux ratio the application imposes. The
   relation is exact in the limit of Knudsen control and worst under bulk control, the
   opposite of the instinct that an interpolation is worst in the middle.
2. **The effectiveness factor of a reacting pellet.** A sphere in pure A running `A -> 2B`
   at a Thiele modulus of 30: Bosanquet overestimates the effectiveness factor
   by 26.96 % <!-- claim: bosanquet_eta_error_bulk --> at Kn = 1e-3,
   14.12 % <!-- claim: bosanquet_eta_error_kn1 --> at Kn = 1 and
   2.97e-7 <!-- claim: bosanquet_eta_error_knudsen --> (relative) at Kn = 1e6,
   each extrapolated to zero cell size from a ladder of 300 to 4800 cells. The
   error falls at every step of the sweep in Kn
   (18 <!-- claim: bosanquet_eta_error_decreasing_in_kn --> steps on the 600-cell sweep), but at
   Kn = 10 it is still 2.67 % <!-- claim: bosanquet_eta_error_kn10 -->. The numbers
   hold for pure A at the surface: with `x_A = 0.1` there, the rest B, the bulk-limit
   error is 3.18 % <!-- claim: bosanquet_eta_error_bulk_xa10 -->. For a slower reaction
   they are smaller; from a Thiele modulus of 10 up they depend much less on it: in pure A
   the bulk-limit error is 5.35 % <!-- claim: bosanquet_eta_error_bulk_phi1 --> at phi = 1,
   25.49 % <!-- claim: bosanquet_eta_error_bulk_phi10 --> at phi = 10 and
   27.43 % <!-- claim: bosanquet_eta_error_bulk_phi100 --> at phi = 100, rising
   from 10 to 30 to 100 at both steps (2 <!-- claim: bosanquet_eta_error_grows_with_phi -->)
   towards 27.65 % <!-- claim: bischoff_limit_error -->, Bischoff's closed form for a
   first-order reaction with volume change (his Table 1 prints the same factor for
   omega C_0 = 1, to its printed digits <!-- claim: bischoff_table1_dev -->).
3. **The isobaric H₂/N₂ counter-diffusion cell.** Graham's law fixes the flux
   ratio at `sqrt(M_A/M_B)`, so Bosanquet's flux error is
   -41.33 % <!-- claim: bosanquet_flux_error_isobaric_bulk --> at Kn = 1e-3 and
   -0.037 % <!-- claim: bosanquet_flux_error_isobaric_knudsen --> at Kn = 1e3
   (eq. 109 with Graham's ratio integrated across the slab in closed form).
4. **The internal pressure.** At Kn = 1e-3 the dusty gas model puts the pellet
   centre at 1.000287 <!-- claim: dgm_centre_pressure_bulk --> times the surface
   pressure and the Bosanquet closure at
   1.99941 <!-- claim: bosanquet_centre_pressure_bulk -->; under Knudsen control
   both sit on Jackson's `sqrt(nu_B)`.

## Validation

Tier 6: no measurement anywhere on this page.

| check | result |
|---|---|
| Jackson's `p_0 = sqrt(nu_B) p` (K&W p. 892, "a 40 % increase" for `nu_B = 2`), at Kn = 1e6 | 41.421 % <!-- claim: jackson_nu2_solved_increase --> increase; departure 1.08e-6 <!-- claim: jackson_centre_pressure_dev --> at worst over `nu_B` = 1 to 4 |
| what that check is | in the Knudsen limit an identity of the scheme on any grid: a check of the `M^-1/2` of eq. (85) and of the stoichiometric source, not of the discretisation |
| that departure is the finite-Kn term of the model | departure × Kn varies by at most 1e-2 <!-- claim: jackson_dev_x_kn_spread_1e5_to_1e8 --> (relative) from Kn = 1e5 to 1e8 on a fixed grid |
| invariance over geometry, Thiele modulus and grid | spread at most 1e-6 <!-- claim: jackson_invariance_spread --> |
| defects the Knudsen-limit check cannot see: `[B^e]` off-diagonals flipped, slab for sphere, five cells | shifts at most 1e-5 <!-- claim: jackson_shift_b_offdiag_flipped -->, 1e-9 <!-- claim: jackson_shift_slab --> and 1e-6 <!-- claim: jackson_shift_five_cells -->; the break table shows each at Kn = 1 or phi = 3 |
| Graham's law, eq. (107), predicted by the isobaric slab, not imposed (an identity of eqs. 82 and 85) | residual at most 1e-10 <!-- claim: graham_law_residual -->; flux ratio at most 1e-10 <!-- claim: graham_flux_ratio_dev --> from `sqrt(M_A/M_B)` |
| finite-volume slab (200 cells) against eq. (109) integrated in closed form | at most 1e-5 <!-- claim: isobaric_fv_vs_closed_form --> |
| p. 887 exponents as local slopes, Knudsen (d0 = 20 nm, 1 kPa) / bulk (20 µm, 1 MPa) | departures 9.00e-4 <!-- claim: scaling_slope_dev_knudsen --> / 1.30e-3 <!-- claim: scaling_slope_dev_bulk -->, falling with Kn at rates -1.00 <!-- claim: scaling_rate_knudsen --> / 1.00 <!-- claim: scaling_rate_bulk --> |
| the same with 400 K in the molecular speed only (pair diffusivities held) / with the borrowed pair diffusivities × 1.3 | Knudsen 1.03e-3 <!-- claim: scaling_slope_dev_knudsen_T400 --> / 6.93e-4 <!-- claim: scaling_slope_dev_knudsen_D1p3 -->; bulk 1.14e-3 <!-- claim: scaling_slope_dev_bulk_T400 --> / 1.69e-3 <!-- claim: scaling_slope_dev_bulk_D1p3 --> |
| finite-volume slopes against closed-form slopes | at most 1e-6 <!-- claim: scaling_slope_vs_closed_form --> |
| `[B^e]` route against eq. (109) with the stoichiometric ratio (an identity of the scheme) / against eq. (110) | at most 1e-12 <!-- claim: dgm_vs_eq109_correct_rho --> / at least 0.1 <!-- claim: dgm_vs_eq110_wrong_rho --> |
| grid order on the effectiveness factor, 50 to 6400 cells | 2.04 <!-- claim: grid_convergence_order --> (finest triple); finest difference at least 1e3 <!-- claim: grid_ladder_over_roundoff --> times the Newton tolerance |
| quoted errors: finest grid against the extrapolated value / what the 600-cell sweep misses at Kn = 1e-3 | at most 1e-4 <!-- claim: eta_extrapolation_worst --> / 1.29e-4 <!-- claim: bosanquet_eta_error_bulk_grid_error --> |
| bulk-limit error at phi = 30 and 100, extrapolated in 1/phi, against Bischoff's eq. (33) | at most 5e-4 <!-- claim: bulk_error_phi_limit_vs_bischoff --> (absolute) |
| geometry index against the classical effectiveness factor of slab, cylinder and sphere | at most 1e-5 <!-- claim: geometry_eta_vs_closed_form_dev --> |
| Bosanquet centre pressure against its closed form `nu_B D_A/D_B` | at most 1e-10 <!-- claim: bosanquet_p0_vs_closed_form --> |
| identities: eq. (85) scalings / closed-form error map against the solver's coefficients | at most 1e-14 <!-- claim: eq85_scaling_dev --> / 1e-14 <!-- claim: closed_form_error_map_dev --> |

Every claim fails at least one row of the defect-injection table on the page.

**Scope.** Binary and scalar (`S3`) by design. The n-component matrix form of the
dusty gas model, the viscous-flow term, and the review's Fig. 44 comparison with
the Remick & Geankoplis capillary measurements are page `A4.3`. Bulk
multicomponent diffusion with no pore is `A4.2`, built from the same review.

## What pymrm adds

The transport skeleton of the binary solver: `construct_grad` for the face
gradients, `construct_div` with `nu` for slab, cylinder or sphere,
`construct_boundary_value_matrices` for the boundary face compositions (the
pellet-centre pressure is read there), `NumJac` with a cell-and-species stencil,
`newton` with bounds; and `pymrm.checks.observed_orders` for the refinement
ladders. The three flux closures and the studies are the page's own; the closed-form
slab flux is eq. (8) of Wakao & Smith (1962) and the large-Thiele-modulus limit eq. (33)
of Bischoff (1965).

## Files

- `index.py` / `index.ipynb`: the page (paired by jupytext).
- `model.py`: `Cell` with the three flux closures, the pellet and isobaric-slab
  set-ups, the closed-form slab flux, the classical effectiveness factor and
  Bischoff's limit for a reaction with volume change.
- `test_model.py`: one pellet solve against Jackson's limit and the stored value,
  the slab against its closed form, the refusal of a flux ratio that would be
  ignored, and a slab with two end pressures that returns the asked flux ratio.
- `data/krishna-wesselingh-1997-porous-media.csv`: the printed constants and
  stated results of the review's dusty-gas sections (tier 6; provenance in the
  sidecar). The review's pair diffusivities are loaded cross-page from the `A4.2`
  dataset.

## Corrections

- 2026-11-16: "the same error is 25.5 % at phi = 10 and 27.7 % at phi = 100"
  quoted values read on the 600-cell sweep grid. Extrapolated to zero cell size the error is
  25.49 % <!-- claim: bosanquet_eta_error_bulk_phi10 --> at phi = 10 and
  27.43 % <!-- claim: bosanquet_eta_error_bulk_phi100 --> at phi = 100.
- 2026-11-16: "the sign flip instead caught by the closure comparison (1.0e0)"
  rested on a solve that had not converged: with the off-diagonals of `[B^e]`
  flipped, the pellet at Kn = 0.01 stops on the non-negativity bound and Newton
  does not report success. Every solve on the page raises unless Newton reports
  success. A smaller defect in the off-diagonals that does converge (a row of the
  break table) moves the closure comparison outside its bound of
  1e-12 <!-- claim: dgm_vs_eq109_correct_rho -->.

- 2026-12-22: "if your pores are small enough for Knudsen diffusion to matter,
  Bosanquet is fine" is wrong. Knudsen diffusion matters well before it dominates: the
  effectiveness factor is still
  14.12 % <!-- claim: bosanquet_eta_error_kn1 --> too high at Kn = 1 and
  2.67 % <!-- claim: bosanquet_eta_error_kn10 --> at Kn = 10. The formula is safe when
  the flux ratio is 1 and the molar masses are equal (as for `A -> B`), or, between two
  faces at equal pressure or in a pellet with one reaction, when
  `|rho - 1| x_A / (1 + Kn)` is below the accepted error.
- 2026-12-22: "Those percentages are conditions-specific, and the condition is the
  Thiele modulus." names the wrong condition. They hold for a pellet in pure A: with
  `x_A = 0.1` at the surface the bulk-limit error is
  3.18 % <!-- claim: bosanquet_eta_error_bulk_xa10 -->, and the Thiele modulus, from 10 up,
  matters much less.
- 2026-12-22: two rows of the Reuse table did not do what they said. For a porosity and
  tortuosity, "`Kn` is unchanged" was not what the code did: `EPS_TAU` reached only the
  Knudsen diffusivity in the transition figure and the scaling check. It now multiplies
  both diffusivities; at the page's value of 1 no number moves. For a different flux
  ratio, "`rho=` on `Cell`" had no effect with the default closure, and between two faces
  at equal pressure Graham's law already fixes the ratio. The row now gives the closed
  form for bulk control and two end pressures, with the pair diffusivity at the local
  pressure, otherwise.
- 2026-12-23: "**Assumptions**, all of them the review's" was wrong for one of them: the
  pellet held the pair diffusivity at its surface value, while the review has it inversely
  proportional to the pressure (p. 887). With the local value the errors of the
  effectiveness factor are 15.79 % <!-- claim: bosanquet_eta_error_kn1_dab_local --> at
  Kn = 1 and 3.39 % <!-- claim: bosanquet_eta_error_kn10_dab_local --> at Kn = 10; the
  headline numbers keep the surface value, and say so.
- 2026-12-22: "and eq. (109)'s stoichiometric subscript" was said to be garbled by the
  OCR. The printed page itself has `nu_{1i}` in the first bracket of eq. (109), a
  misprint of the review; the formula used, with `nu_1`, is right.
- 2026-12-27: for a flux ratio other than Graham's, when the wall counts, the Reuse table said
  "and the default `dgm` finds the ratio". By default `dgm` keeps the pair diffusivity constant,
  while the two faces are at different pressures. For Kn = 0.7, a mass ratio of 5, a flux
  ratio of 2.5 and mole fractions of A of 0.7 and 0.2 it then finds a flux of A about a quarter too high and a ratio near 2.1. With `dab_local=True` and
  concentrations relative to one face it finds the right flux and ratio; `test_model.py` checks both.
- 2026-12-27: the rule "below the error you accept" lacked a condition. It holds between two
  faces at equal pressure and in a pellet with one reaction. For equal and opposite fluxes of
  gases with unequal masses it gives 0, while a flux calculated with a uniform pressure is wrong.
- 2026-12-27: "They depend much less on the Thiele modulus" holds from a Thiele modulus of 10 up.
  For slower reactions the errors are smaller:
  5.35 % <!-- claim: bosanquet_eta_error_bulk_phi1 --> at phi = 1.
- 2026-12-27: "the Bosanquet error grows with it, somewhat less than in proportion" (the surface
  mole fraction) holds for more than one mole of B per mole of A; for less than one it grows
  somewhat more than in proportion. The closed form for a stagnant second gas, or a
  small flux ratio, also needs a Knudsen number far below `x_B + rho x_A` at the face with the most A.
- 2026-12-27: "because a thinner reacting shell samples the" composition near the surface was the wrong
  cause for the growth of the error with the Thiele modulus. In a slab the shell gets thinner too, and the
  error stays the same from 10 up. The effectiveness factor of a slow reaction depends less on the diffusivity.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```
