# A3.2: Higbie penetration theory

Penetration theory (Higbie) replaces the steady film of film theory by liquid that
is exposed to the gas for a fixed contact time `t_exp`, absorbs by unsteady
diffusion and is then replaced, so that `k_L = 2 sqrt(D_AB / pi t_exp)` goes as the
square root of the diffusivity where film theory has the diffusivity itself. **For a
smooth laminar falling film the formula gives the total uptake to within 1 % of the
full film equation as long as the penetration depth `sqrt(4 D_AB t_exp)` does not exceed
0.475 <!-- claim: pen_depth_over_delta_at_1pct --> of the film thickness
(`Lambda = D_AB L / (v_max delta^2)` up to 0.0564 <!-- claim: lambda_star_1pct -->).**
The contact time is not fitted: it is `L/v_max` for a wetted wall and the bubble
diameter over its rise velocity for a rising bubble, and for the one measured bubble
coefficient on this page (Hammerton and Garner, quoted by BSL) the formula deviates
from it by -12.0 % <!-- claim: higbie_kL_vs_hg_measured_rel -->. The page does not test the
square-root dependence, which needs coefficients at several diffusivities and which
Bird, Stewart and Lightfoot (p. 708) report as confirmed by experiment in several
gas-liquid systems; it reads the
model from their book and from Froment, not from Higbie's 1935 paper.

## Where the model comes from

R. Higbie, *Trans. AIChE* **31**, 365-389 (1935) is the origin. It is pre-DOI,
it is not among the sources read, and **it was not consulted**. Everything here is read from
**Bird, Stewart & Lightfoot, *Transport Phenomena*, 2nd edn (Wiley, 2002),
section 18.5** (book pp. 558-561), which derives the result, names the
"penetration model", attributes it to Higbie in the same paragraph and prints the
full citation in a footnote that also credits him with having "provided the basis
for the 'penetration model' of mass transfer". Every equation number on the
page is BSL's, and every digit was read on 300 dpi renders at the scan's native
resolution; its ABBYY text layer destroys equations and was used only to find
pages.

BSL cites the 1935 paper for the approach (p. 560), for the bubble estimate with
`t_exp = D/v_t` (p. 561, note 5), for the Sherwood range of a clean spherical
bubble (Eq. 22.3-46, p. 687) and for "hypothetical surface residence times"
(p. 640). This page says of the paper only what BSL and Froment print (Froment: his
"Higbie's uniform age"). The falling film contact time `t_exp = L/v_max` is BSL's
section 18.5.

**Froment, De Wilde & Bischoff, 3rd edn (Wiley, 2011), section 6.4** is a
cross-check only: an independent statement of the same constant, the closed-form
enhancement factor for Higbie's uniform surface age, and Table 6.4.2.1.
Levenspiel names and cites Higbie but neither derives nor tests him, and is not
used.

## How it is solved

`Film` (`model.py`) marches BSL's Eq. 18.5-7 (parabolic velocity profile, no-flux
wall) or Eq. 18.5-11 (plug flow, deep domain) in the flow direction. The
transverse operator comes from `construct_grad` and `construct_div`, assembled
once; the interfacial flux is read with `compute_boundary_values`. Each step is
one banded solve (scipy) on steps uniform in `sqrt(zeta)`, by backward Euler with
Richardson extrapolation in the step. The page measures that choice against BDF2
and Crank-Nicolson at equal cost, and locates the 1 % threshold with
`pymrm.checks.find_roots`; refinement studies use `pymrm.checks.observed_orders`.

## What the page establishes

- **Problem 18A.4 reproduced two ways, each scoped to what it tests.**
  Eq. 18.5-18 gives 0.27351 <!-- claim: wa_closed_gmol_per_hr --> g-mol/hr against the printed 0.273
  (+0.188 % <!-- claim: eq18518_vs_printed_18A4_rel -->); a pymrm march of
  Eq. 18.5-11, read as the outlet mixing cup, gives the same to the march's grid
  error. The two routes are *not* independent end to end: the wetted width, the
  3/2, the solubility conversion and the units enter both and cancel out of the
  ratio, so the cross-route gap tests the dimensionless `Phi(Lambda)` against
  `sqrt(4 Lambda / pi)` and nothing else. The +0.188 % against the printed
  answer is what tests the prefactor. It is a hair *outside* three-figure
  rounding; two unprinted inputs (the density of water, the molecular weight of
  Cl2) are each worth about that much, and so is half a unit in the last printed
  digit of the diffusivity. Neither unprinted value is adopted.
- **A printed defect in the pinned source.** Problem 18A.7(a) says "Use
  Eq. 18.5-20" and prints Eq. 18.5-19's answer. The two differ by exactly
  sqrt(3). Reported, not repaired.
- **One measured coefficient to set it against.** For the same bubble the penetration
  prediction carries no adjustable constant, `t_exp = D/v_t`, and comes out
  **-12.0 % <!-- claim: higbie_kL_vs_hg_measured_rel -->** from Hammerton &
  Garner's measured `k_c`. Creeping flow would be
  -49.2 % <!-- claim: creeping_kL_vs_hg_measured_rel --> from it.
- **The three-way comparison, taken.** Froment's Table 6.4.2.1 puts film, surface
  renewal and penetration side by side. Its surface-renewal column rounds correctly everywhere; its film column is high by
  one unit in the last printed place at 2 <!-- claim: froment_t6421_film_cells_off_rounding -->
  of six; **its penetration column disagrees with the formula printed at its own
  head at all 6 <!-- claim: froment_t6421_penetration_cells_off_rounding -->**,
  and one cell is impossible as printed (0.94, where an enhancement factor cannot
  be below 1); a second, 10.39 at gamma = 10, lies above the surface-renewal
  10.05, while the closed forms put penetration between film and renewal at every
  gamma.
- **The penetration approximation, decomposed.** BSL gives two reasons for
  Eq. 18.5-11 (the solute has the impression that the film moves at `v_max`, and it
  does not sense the wall) and does not say how much each is worth. Solving
  Eq. 18.5-7, which BSL sets up and then declines to solve, at Lambda = 0.1: the
  finite film costs 4.0e-6 <!-- claim: wall_effect_series_at_lambda_0p1 --> **if the
  liquid moves at `v_max` everywhere** (exact series; the solver refined to 4800
  cells gives 4.0e-6 <!-- claim: wall_effect_solver_refined_at_lambda_0p1 -->),
  while the parabolic velocity profile, with the wall in place, costs
  1.92 % <!-- claim: profile_effect_at_lambda_0p1 -->. The factor
  4810 <!-- claim: profile_over_wall_effect_at_lambda_0p1 --> is that ratio, for
  this order of switching; it is not the effect of the wall on the real film, which
  the page does not compute. The total uptake of Eq. 18.5-18 is within 1 % of the
  full equation for Lambda up to 0.0564 <!-- claim: lambda_star_1pct -->, a
  penetration depth `sqrt(4 D t_exp)` at the outlet that reaches 0.475 <!-- claim: pen_depth_over_delta_at_1pct -->
  of delta; the local flux of Eq. 18.5-17 reaches 1 % already at
  Lambda = 0.0194 <!-- claim: lambda_star_flux_1pct -->, penetration depth
  0.278 <!-- claim: pen_depth_over_delta_at_flux_1pct --> of delta.
- **An estimate of the film thickness of Problem 18A.4.** The problem prints none.
  BSL Eq. 2.2-22 for a smooth film on a vertical wall, with the viscosity of water
  at 20 C (Table 1.1-2; the column is at 16 C, where water is more viscous, so the film
  is somewhat thicker and the correction smaller), gives about 233 <!-- claim: film_delta_estimate_um -->
  um, so Lambda is about 0.0114 <!-- claim: film_lambda_estimate --> and the
  full equation lowers the absorption rate by about
  0.19 % <!-- claim: film_correction_estimate -->. That is an estimate, not a
  prediction for that column: at the Reynolds number of such a film BSL reports
  pronounced rippling.

## What it does not do

It does **not** test the sqrt(D) exponent: one measured coefficient at one
diffusivity cannot. BSL (p. 708) states that it was confirmed experimentally in
several gas-liquid systems, and Calderbank and Moo-Young
([`A3.6`](../A3.6-calderbank-moo-young/)) report it for bubbles above 2.5 mm. What is new here is that on this datum penetration theory, with BSL's contact
time `D/v_t` for a sphere, has no free constant. It deviates from the
measurement by -12.0 % <!-- claim: higbie_kL_vs_hg_measured_rel -->. BSL calls that contact time
a rough approximation, and the cause of the 12 % is not established here. Film theory
and surface renewal each fit this single datum exactly with one free constant
([`A3.3`](../A3.3-danckwerts-surface-renewal/)).

The measurement is quoted from BSL, not consulted; BSL prints no error bar for
it and none is invented.

## Corrections

- 2026-12-24: said of the sqrt(D) exponent "Nothing on disk tests it for this case"
  and that "nothing on disk settles it". This page's own coefficient, at one
  diffusivity, does not test it, but BSL (p. 708) states that the square-root
  dependence has been confirmed experimentally for the liquid phase in several
  gas-liquid systems, and Calderbank and Moo-Young (`A3.6`, p. 41) report the 1/2
  power for bubbles above 2.5 mm and the 2/3 power for small rigid-sphere bubbles.
- 2026-12-24: said "That one sentence and that footnote are all BSL prints about the
  1935 paper". BSL cites Higbie's paper also for the bubble estimate with
  `t_exp = D/v_t` (p. 561, note 5), for the Sherwood range of a clean spherical
  bubble (Eq. 22.3-46, p. 687) and for hypothetical surface residence times
  (p. 640).
- 2026-12-24: listed "Four exponents, then, in one chapter", with 1/3 for a
  surfactant-skinned bubble, as BSL prints on p. 561. The solid-sphere equation BSL
  refers to (Eq. 22.3-21) gives the 2/3 power of the diffusivity at large Sc (1/3 is
  the power of Sc), as do BSL section 18.6 and Calderbank and Moo-Young. The
  exponents are 1 (film of fixed thickness), 1/2 (mobile interface) and 2/3 (rigid
  interface).
- 2026-12-24: called the exact wall series one "that the books do not print". BSL
  prints it for the heating of a finite slab (Eq. 12.1-31, p. 377), and the page's
  series is that one integrated over the film.
- 2026-12-24: said "the penetration formula is within 1 % of the full equation
  whenever the penetration depth stays below" a threshold. That holds for the total
  uptake of Eq. 18.5-18; the local flux of Eq. 18.5-17 reaches 1 % already at
  Lambda = 0.0194 <!-- claim: lambda_star_flux_1pct -->.
- 2026-12-24: said "they are worth a factor" 4810 apart, as though that were the
  weight of the wall in the real film. The ratio compares the wall effect with the
  liquid at `v_max` everywhere with the profile effect, for that order of switching;
  the wall effect of the real film is not computed on this page.
- 2026-12-24: said "BSL justifies Eq. 18.5-11 with two arguments as though they were
  one". BSL gives two reasons and does not say how much each is worth.
- 2026-12-24: said "The film thickness of Problem 18A.4's column is not printed and
  is not inferred". BSL Eq. 2.2-22 and the viscosity of water at 20 C (Table 1.1-2)
  give a smooth-film estimate of 233 <!-- claim: film_delta_estimate_um --> um, with
  a lowering of the absorption rate of
  0.19 % <!-- claim: film_correction_estimate -->; it is an estimate, because BSL
  reports rippling at the Reynolds number of such a film.
- 2026-12-24: said "Those two numbers are the whole of the practical difference
  between the three models on this axis" (gamma = 1). Over gamma from 10^-3 to 10^3 the
  largest gaps are 6.3 % <!-- claim: froment_max_gap_penetration_vs_film --> (penetration
  against film) and 8.8 % <!-- claim: froment_max_gap_renewal_vs_film --> (renewal
  against film), and Froment, who concludes that the choice of the model matters little,
  also reports one larger difference: reversible reactions whose product diffuses more slowly than the reactant, where film and
  surface renewal can differ by a factor of 2.
- 2026-12-24: said "two cells are impossible on the printed digits alone". Only 0.94
  is, since an enhancement factor cannot be below 1. The cell 10.39 at gamma = 10
  lies above the surface-renewal cell of its row, against the order the closed forms
  give at every gamma, which the table does not print.
- 2026-12-24: said Froment compared "film, surface renewal and penetration" theories.
  Froment compares film, surface renewal and film penetration theories; the last is
  the model of Toor and Marchello with surface elements of limited depth, not the
  penetration model of this page.
- 2026-12-24: said that a surfactant skin makes bubbles behave as solid spheres. BSL
  (p. 561) says this of small bubbles.
- 2026-12-24: said "so it is the only one of the three that can be wrong, and it is,
  by 12 %". The comparison tests the contact-time rule `D/v_t`, which BSL calls a
  rough approximation, the bubble shape and the measurement together, and the
  measured coefficient lies above the upper end of BSL's range for a clean spherical
  bubble (Eq. 22.3-46); the cause of the gap is not established.

- 2026-10-31: said the solver "cannot see the wall effect at all", because at its
  settings its discretisation error was of the same size (its estimate 1.04e-5
  against the exact 4.0e-6), and called that the strongest statement that the
  effect is negligible. That holds for the 600-cell grid only, whose grid error
  (6.4e-6 at Lambda = 0.1) exceeds the effect. Refined to 4800 cells (grid order
  2.00) with steps 6400/12800, the solver gives
  3.988e-6 <!-- claim: wall_effect_solver_refined_at_lambda_0p1 -->, within
  1.0e-4 <!-- claim: wall_effect_refined_vs_series_rel --> of the series; the
  remainder is the extrapolated step error, which falls about 16 times for four
  times the steps.
- 2026-10-31: called the worst deviation of the march from the exact wall series,
  7.2e-6 <!-- claim: wall_series_vs_pymrm_worst_rel -->, the size of the solver's
  marching error. It is the grid error: doubling the cells divides it by 3.9 at
  every Lambda; the extrapolated step error at the same steps is about 3e-8.
- 2026-10-31: said the marching step is the larger error, and that this holds
  a fortiori at the production settings. It holds for the raw march; every
  production value is extrapolated in the step, and then the grid error is the
  larger. On the deep plug-flow case (800 cells) the grid error is
  2.8e-6 <!-- claim: space_err_n800 --> against an extrapolated step error of
  3.3e-8 at steps 800/1600; on the production film (600 cells, steps 800/1600)
  the smallest ratio of grid error to step error over Lambda from 1e-4 to 0.2 is
  46 <!-- claim: production_grid_over_step_err_min -->.
- 2026-10-31: gave the grid order as 2.07, from errors against the finest grid
  taken as exact. From successive differences of three levels it is 2.00 (1.997
  to 1.999); the grid error at 400 cells is 1.12e-5
  <!-- claim: space_err_n400 -->, not 1.05e-5.
- 2026-10-31: called the 1.3e-12 gap between Froment's Eq. 6.4.2-8 and the
  quadrature of his Eq. 6.4.2-4 pure round-off. It was the default tolerance of
  `scipy.integrate.quad`; at relative tolerances of 1e-10 and 1e-13 the gap is
  about 2e-14 both times, which is round-off.
- 2026-10-31: labelled the mixing-cup identity (outlet inventory equals the
  integrated interfacial flux) structural. It is an identity of backward Euler on
  the conservative scheme, but a defect in the cup weight or in the flux reading
  breaks it, so it is checked as a bound with break rows. A break row "arithmetic
  instead of harmonic face mean" injected no defect (the diffusivity is uniform)
  and is gone.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        Film (the finite-volume march), phi_extrapolated, phi_penetration,
                phi_wall_series
test_model.py   fast checks of model.py and two stored claims
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
data/           three CSVs of printed numbers, each with a provenance sidecar
```

Runtime about 35 s.
