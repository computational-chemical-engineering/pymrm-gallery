# J1.7: Rosen (1952), fixed-bed breakthrough with solid diffusion into spheres

Rosen (1952) solved exactly how a step in the feed concentration breaks through a fixed bed
with a linear isotherm, a liquid film around each particle and diffusion inside homogeneous
spheres, and gave an error-function form for long beds that he calls "accurate to 1 percent",
without saying what the percent is of. This page computes the exact curve by two inversions
that share only the transform, and compares the error-function form with it at conditions that
span his stated range, a bed length group $\gamma x \ge 50$ and a film group $\nu \le 0.01$.
**Over that range the form gives the time to reach a breakthrough between 5 and 95 percent,
counted from the moment the liquid that entered at the step reaches the outlet, within 0.73 % <!-- claim: r3_b_worst_big -->, but the concentration at a given
time only within 0.014 <!-- claim: r3_a_worst_big --> of the feed.** Both largest errors occur in the shortest bed with the
largest film. There the error in concentration comes mostly from the skewness of the exact curve,
which the symmetric form cannot carry.

From Rosen, J. B., *Kinetics of a fixed bed system for solid diffusion into spherical
particles*, *Journal of Chemical Physics* **20** 387-394 (1952),
[doi:10.1063/1.1700431](https://doi.org/10.1063/1.1700431).

- **Structures:** `S4` (1-D convection with exchange)
- **Runtime:** see `meta.yaml`.

## What the page does

Rosen solved the step response of a linear fixed bed with a liquid film and solid
(homogeneous particle) diffusion into spheres exactly, as a real integral (eq. 25), and gave
a long-bed error-function form (eq. 37) that he called "accurate to 1 percent" for
"γx≧50 and ν≦0.01" (p. 393). The paper does not say what the percent is of. The sentence attaches it to the
expression for u, so (a) is the direct reading. The page
computes the exact curve by two inversions that share only the transform, reproduces
Tables II and IV, and tests eq. 37 over the whole stated range under two readings set in
the plan before the page was built: (a) the largest error in concentration, as a fraction of the feed; (b) the
largest relative error in the throughput at which a given fraction breaks through, over
a central band of breakthrough fractions (stated on the page). The paper's model is solid diffusion.

## Findings

- **Reading (a), concentration: above a sharp "1 percent" at the lower end, inside its rounding everywhere.** The
  largest error of eq. 37 is 0.0128 <!-- claim: r3_a_gx50_nu0 --> of the feed at the
  shortest stated bed without a film and 0.0140 <!-- claim: r3_a_T --> with the largest
  stated film; it falls to the stated "1 percent" at a bed length group of 81.3 <!-- claim: r3_gx_a_nu0 -->
  and 121.9 <!-- claim: r3_gx_a_nu0p01 --> respectively. Taken as a sharp bound, "1 percent" is exceeded at
  12 <!-- claim: r3_a_nodes_fail --> of the 40 <!-- claim: r3_nodes_big_total --> ladder
  nodes inside the stated range; at the one digit the paper prints, at
  0 <!-- claim: r3_a_nodes_round_fail -->. With the largest film its floor, however long
  the bed, is 0.0059 <!-- claim: r3_floor_nu0p01 -->.
- **Reading (b), throughput on fractions 0.05 <!-- claim: r3_band_lo --> to 0.95 <!-- claim: r3_band_hi -->: within "1 percent".**
  The largest error is 0.59 % <!-- claim: r3_b_gx50_nu0 --> and 0.73 % <!-- claim: r3_b_T -->
  at the two corners, within "1 percent" from a bed length group of
  30.9 <!-- claim: r3_gx_b_nu0 --> and 32.2 <!-- claim: r3_gx_b_nu0p01 -->, and above it at
  0 <!-- claim: r3_b_nodes_fail --> nodes inside the stated range. The largest error sits at an
  end of the band: at the shortest stated bed length group it holds for symmetric bands that start at
  0.0248 <!-- claim: r3_band_edge_nu0 --> or later (0.0278 <!-- claim: r3_band_edge_nu0p01 --> with the film).
  On the wider band 0.01 <!-- claim: r3_band_sens_lo --> to 0.99 <!-- claim: r3_band_sens_hi -->
  it is 1.59 % <!-- claim: r3_b_sens_gx50_nu0 --> without a film at that length and
  1.46 % <!-- claim: r3_b_sens_T --> at the corner with the film.
- **Cause.** Eq. 37 is eq. 26 with Table II's small-argument forms and no film, an
  identity to round-off. It carries the mean of the curve and, without a film, its variance,
  but not its skewness. Adding the film's variance moves the largest error at the corner only to
  0.0127 <!-- claim: r4_filmvar_T -->; adding the third cumulant brings it to
  0.00060 <!-- claim: r4_edgeworth_T -->. For a bed length group from 5 and a film group up to
  0.1 the largest error of that Edgeworth form is 0.008 <!-- claim: ew_worst -->. The form
  with the film's variance is Rosen's own: eq. 5 of his later paper (Ind. Eng. Chem. 46, 1590, 1954,
  [doi:10.1021/ie50536a026](https://doi.org/10.1021/ie50536a026), p. 1591).
- **Table IV.** The exact column reproduces at all but
  1 <!-- claim: r2_u_cells_off_print --> of the 5 <!-- claim: r2_u_total --> finite entries; at the σθ row printed "1.0" the print "0.808" is
  12.8 <!-- claim: r2_u_st1p0_halfunits --> half-units from 0.814416 <!-- claim: r2_u_st1p0 -->.
  The saddle-point columns: λ0 misses its print in
  3 <!-- claim: r2_l0_cells_off_print --> of 6 <!-- claim: r2_l0_total --> rows, two of them at the rounding boundary (at most 1.01 <!-- claim: r2_l0_second_halfunits --> half-units); u0 in
  6 <!-- claim: r2_u0_cells_off_print -->, δ0 in 5 <!-- claim: r2_d0_cells_off_print -->,
  u0(1 + δ0) in 6 <!-- claim: r2_p_cells_off_print --> of 7 <!-- claim: r2_sp_total -->. Rosen's last
  column agrees with his own printed $u_0$ and $\delta_0$ in every row
  (0 <!-- claim: r2_cons_rows_off --> rows beyond rounding). The two inversions agree to below
  1e-12 <!-- claim: v1_gap_T -->, far below the "1 percent" that decides.

These are tests of the paper's formulas against its own exact solution; no measured
breakthrough curve is compared.

## Assumptions

- Linear isotherm, constant D and h, uniform spheres, a step into a clean bed, no axial
  dispersion (the paper's model). The verdicts cover the film groups of the stated range.
- The two readings of "1 percent" and the throughput band are the page's choice, set
  in the plan before the page was built. A relative error in concentration is a third
  possible reading, not used as a test: on that band it is already 12 % <!-- claim: r3_rel_gx50_nu0 -->
  at the shortest stated bed without a film and 4.2 % <!-- claim: r3_rel_T --> with the largest film.
- The bed length and time groups follow Rosen's definitions: m is the void volume per volume of adsorbent,
  ε/(1 - ε), not the void fraction ε, and v is the velocity in the voids.

## Corrections

- 2026-12-27: the Reuse section said that `L=30` in the `ldf` form leaves an error up to 7e-5 at γx = 1. That holds only
  from σθ of about 0.03 on; at σθ = 0.001 the error is 1.5e-3. The section now gives a rule for the error of a cut-off, with a test.
- 2026-12-27: the Reuse section named `u_edgeworth` without its arguments. It takes τ = 3σθ/2, not σθ.
- 2026-12-27: the error text of `Exact` called γx/ν of 50 or more safe. That was tested for γx ≥ 0.1; at γx = 0.01 the
  constructor can still stop.
- 2026-12-23: the Reuse advice gave `Exact(gx, nu, st_max)` for any linear bed with a film, and its `ldf` form,
  without a range. Without a cut-off of your own `Exact` was tested for γx ≥ 0.1 with γx/ν ≥ 50 (or ν = 0), and the `ldf` form
  needs γx > 8(1 + 5ν); at γx/ν ≤ 40, or below the `ldf` limit, it stops with an error, and `talbot` (for `ldf`, a cut-off `L`) is the way to go.
- 2026-12-23: said that Rosen evaluated the integral "by hand quadrature". The paper says that it was evaluated
  numerically and names no method; Mrs. Theresa Ames and Miss Anna Potter did the computing for Tables II and IV (p. 393).
- 2026-12-23: said that a relative error in concentration "cannot be meant". It is a possible reading, and eq. 37
  does not meet 1 percent in it at the shortest stated bed.
- 2026-12-23: the advice to use the Edgeworth form for concentrations within 0.01 of the feed had no range; it was
  tested for γx ≥ 5 and ν ≤ 0.1.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/rosen-1952-*.csv` | Table II, Table IV and the statements tested, each with its provenance sidecar |
| `data/check_values.csv` | values of the page's functions at one test condition from a second route, asserted before any claim |

There is no `model.py`: the page is closed-form and its functions live in `index.py`.
