# B1.2: Aris generalised shape modulus

From Aris, R., *On shape factors for irregular particles. I. The steady state
problem. Diffusion and reaction*, Chemical Engineering Science **6**(6) 262-268
(1957), doi:10.1016/0009-2509(57)85028-3.

- **Structures:** `S3` (1D steady BVP), `S13` (multi-dimensional geometry)
- **Source:** `index.py` (paired with `index.ipynb`); the solver in `model.py`,
  tested by `test_model.py`
- **Runtime:** about 55 s

One review blocker is open; see below and `meta.yaml`'s `blocker` block.

**For a first-order, isothermal reaction in a pellet without external film
resistance, take particle volume over external surface area as the length in the
Thiele modulus and read the effectiveness factor off the flat-plate curve. Count every face that the gas
reaches, also the wall of an open hole, and no sealed face. For the fourteen shapes computed
here the result is never too low. The effectiveness factor, which runs from 0 to 1, comes out up to
0.1165 <!-- claim: band_all_shapes --> too high, near a modulus of 1. As a share of the true value the error is
largest near a modulus of 1.5 <!-- claim: plate_over_cube_max_pct_Lambda -->:
21 <!-- claim: plate_over_cube_max_pct --> %. The lowest of the fourteen is the cube, not the sphere: at the same modulus it
lies up to 3.9 <!-- claim: cube_below_sphere_max_pct --> % below the sphere, while
a circular cylinder two diameters long lies up to
0.95 <!-- claim: cyl_LD2_below_sphere_max_pct --> % below it. This is not a
bound for every pellet: five plates of very different thickness, joined into one
wide particle, fall 0.164 <!-- claim: stepped_plate_below_plate_curve --> below
the plate curve at a modulus of 1.32 <!-- claim: stepped_plate_modulus -->, and a
layer on the wall of a hole, reached only from inside the hole, lies above it.**

## Results

- Eqs. 15-17 reproduce 19 of the 21 Table 1 entries to
  0.00078 <!-- claim: table1_worst_19_entries -->, within one unit of the
  printed third decimal. The other two are the cylinder column at Lambda = 5 and
  10, printed 3.8 <!-- claim: cyl_printed_high_pct_Lambda5 --> % and
  2.6 <!-- claim: cyl_printed_high_pct_Lambda10 --> % above eq. 16, while the
  plate and sphere columns are right at those moduli to
  0.0003 <!-- claim: table1_plate_sphere_worst_Lambda_5_10 -->. No single
  rescaling of Lambda fits both cells (0.961 <!-- claim: cyl_printed_needs_Lambda_factor_5 -->x
  and 0.974 <!-- claim: cyl_printed_needs_Lambda_factor_10 -->x), so they are
  reported as slips, not corrected.
- The spherical-shell expression reproduces his five printed values to
  0.00041 <!-- claim: shell_formula_vs_printed -->, approaches eq. 17 as p^3 and
  eq. 15 linearly in 1 - p, and gives 0.7227 <!-- claim: shell_formula_p075 -->
  at p = 0.75, which decides between the two printings (1995: 0.723, 1957 OCR: 728).
- Aris's case (iv) series is right with p read as radius:length (his
  nomenclature): the 2-D solve matches it to
  4.2e-4 <!-- claim: fincyl_series_p_as_nomenclature --> on 160 radial cells,
  and that gap is grid error (the ladder's Richardson limit lies below
  1e-5 <!-- claim: fincyl_extrapolated_vs_series --> from the series). Read as
  in his running text, the series is off by
  47 % <!-- claim: fincyl_series_p_as_running_text --> of the solved value.
- Over fourteen shapes the band is
  0.1165 <!-- claim: band_all_shapes --> wide at its widest, against
  0.0918 <!-- claim: band_aris_plate_sphere_max --> for plate to sphere,
  1.27 <!-- claim: band_ratio_all_over_aris -->x. The plate is its upper edge and
  the cube its lower edge at all 28 <!-- claim: sweep_points_cube_lowest -->
  swept moduli.
- **The sphere is not the floor.** At the same v_p/s_x = a/3 the cube lies up to
  0.0261 <!-- claim: cube_below_sphere --> below it (3.6 <!-- claim: cube_below_sphere_pct_there --> %
  there), and up to 3.9 <!-- claim: cube_below_sphere_max_pct --> % in relative
  terms; the cylinder of length 2a lies between them at all
  28 <!-- claim: sweep_points_cyl2a_between_sphere_cube --> swept moduli. At equal volume the sphere
  has the lowest eta of the five shapes compared, at all
  28 <!-- claim: equal_volume_points_sphere_lowest --> swept moduli. Aris states
  this for all particles; Luss and Amundson, "On a conjecture of Aris: Proof and
  remarks" (AIChE J. 13, 759-763, 1967, doi:10.1002/aic.690130431), prove it for a
  first-order reaction in an isothermal body without holes.
- **For round extrudates the sphere curve is nearly a floor.** At equal Lambda a
  circular cylinder with all faces exposed lies up to
  2.6 <!-- claim: cyl_LD1_below_sphere_max_pct --> % below it at length/diameter
  1, 0.95 <!-- claim: cyl_LD2_below_sphere_max_pct --> % at 2 and
  0.055 <!-- claim: cyl_LD3_below_sphere_max_pct --> % at 3; at 4 and 6 it is
  above it at all 56 <!-- claim: cyl_LD4_LD6_points_above_sphere --> points.
- **The band is not a general bound.** The five plates of Aris's mixture example,
  joined into one wide stepped plate, lie
  0.164 <!-- claim: stepped_plate_below_plate_curve --> below the plate curve at
  a modulus of 1.32 <!-- claim: stepped_plate_modulus --> (their harmonic mean, eq. 20). A
  layer on the wall of a hole (outer/inner radius 1.5), exposed on the inside only,
  lies up to 0.046 <!-- claim: hole_wall_layer_above_plate_max --> above it, and a
  thicker layer further; the
  pymrm solve matches its closed form to
  6.9e-7 <!-- claim: hole_wall_layer_pymrm_vs_closed_form -->.
- Eq. 18, eta Lambda -> 1, holds for five shapes including two with edges: the
  references extrapolate to 1 within
  1.2e-4 <!-- claim: eq18_reference_extrapolated_worst_dev --> (the line fit; the
  cylinder reference, a closed-form axial sum, is truncated by
  5e-8 <!-- claim: eq18_cyl_reference_truncation_Lambda50 --> at Lambda = 50),
  the pymrm solves within 0.0011 <!-- claim: eq18_extrapolated_worst_dev -->,
  mostly their grid error at Lambda = 50.
- Eqs. 19-20 reproduce his worked mixture example (mean modulus and eta at it);
  eq. 19 gives 0.4936 <!-- claim: mixture_eta_eq19 --> for the third number,
  which the text layer of the 1995 reprint reads as 0.397 and that of the 1957 scan
  as 0.897. The 1957 layer reads 3 as 8 elsewhere (0.432 as 482), so the printed
  number is probably 0.397; neither page image has been seen. A possible cause is a
  term left out: without Lambda = 2 the sum gives
  0.3972 <!-- claim: mixture_eta_eq19_without_Lambda2 -->.

pymrm against the references: 1-D to
2.4e-4 <!-- claim: pymrm_1d_worst_rel --> (n = 400, Lambda up to 20), square rod
8.2e-6 <!-- claim: square_rod_vs_series -->, cube on 32^3
7.5e-5 <!-- claim: cube_vs_series_n32 -->, the sweep's rod and finite cylinders
(graded grids) within 3.9e-3 <!-- claim: sweep_pymrm_vs_series_worst --> up to
Lambda = 20. The cube's curve in the sweep is its eigenfunction series at every
Lambda. The 3-D solve checks it closely at Lambda = 1; at Lambda = 20 the uniform
24^3 and 32^3 grids differ by 11 % <!-- claim: cube_n24_n32_gap_Lambda20 -->, and a
20^3 grid graded toward the exposed faces is off the series by
3.4 <!-- claim: cube_graded_n20_vs_series_Lambda20_pct --> %.

Rester and Aris (Chem. Eng. Sci. 24, 793-795, 1969,
doi:10.1016/0009-2509(69)80070-9) treat the effect of shape on the effectiveness
factor (not consulted). The page's results have not been compared with that paper and
are not claimed to be new.

## Data

Three small tables of the author's own computed values (Table 1, the section 3
shell table, the section 4 mixture example), each with a provenance sidecar.
**Provenance tier 6, not experimental**: Aris (1957) reports no measurements.

## Getting the paper: read the 1995 reprint, not the 1957 scan

Aris (1957) is closed access. It was retrieved through the Elsevier article
retrieval API (PII `0009250957850283`) under an institutional subscription. That
scan's text layer is the publisher's OCR of a mid-dot-decimal typesetting and is
useless for numbers: Table 1's 0.698 comes out as `898`, 0.432 as `482`.

**Chemical Engineering Science reprinted the paper verbatim in 1995** for its
Golden Jubilee, 50(24) 3899-3903, doi:`10.1016/0009-2509(96)81819-7`, PII
`0009250996818197`, and that re-typesetting OCRs cleanly. Both were retrieved
and every transcribed number is one on which the two agree, or the disagreement
is stated. **This is worth trying for any pre-1970 CES classic.**

## What could NOT be obtained

The entitlement returns a **one-page preview PDF only**, for both printings
(journal pages 262 and 3899). Table 1 is on page 265 / 3901, and the
article-object endpoint holds no page images for either PII. The 1957 PDF in
`~/papers/pymrm-gallery/` (`Aris1957-shape-generalised-modulus-CES6-262-PREVIEW1P.pdf`)
is that same one-page preview. The blocker needs a full PDF from the maintainer.

## The sign trap

The low end of every axis carries `{"a": 1, "b": 0, "d": 0}`: with the
**outward** normal that is dchi/dn = 0, symmetry for a solid shape and a
*sealed* face for the shell. Mark the shell's inner face exposed by mistake and
you get a perfectly convergent solution to a different problem, with no warning.

## Relationship to B1.1

`B1.1` plots the Aris collapse for Thiele's three geometries. This page is about
the other shapes, and cross-links to `B1.1` rather than
restating it.

## Corrections

- 2026-11-01: the notebook said that reading p as in the running text puts the
  case (iv) series out by up to 40 %; it is
  47 % <!-- claim: fincyl_series_p_as_running_text --> of the solved value (as
  this README already said).
- 2026-11-01: said that every shape in the sweep other than the cube is solved
  with pymrm on a uniform grid, within 3e-3 of an exact reference at
  Lambda = 20. The plate, long cylinder, sphere and shells are closed forms, and
  on the uniform grids the finite cylinders were off by up to
  3.3 <!-- claim: sweep_disc_uniform_grid_worst_pct --> % at Lambda = 20 (the
  flat disc, l/a = 0.25). On grids graded toward
  the exposed faces they are within
  3.9e-3 <!-- claim: sweep_pymrm_vs_series_worst -->, and the ordering is read
  from the references.
- 2026-11-01: said eqs. 15-17 reproduce 19 of the 21 Table 1 entries to the
  printed rounding. Two of the nineteen (cylinder at Lambda = 0.5, sphere at
  Lambda = 2) are one unit off in the third decimal; 17 round to the printed
  digits.
- 2026-11-01: said the cube converges at second order, quoting an error ratio of
  2.29 for a 1.33x refinement. That ratio is order 2.9; from successive
  differences on 8^3, 16^3 and 32^3 the order is between 2 and 3
  (2.8 <!-- claim: cube_order_8_16_32 -->), the grids being pre-asymptotic.
- 2026-11-01: said that beyond Lambda of about 5 the cube's curve is its
  eigenfunction series rather than a pymrm solve. The sweep takes the cube from
  its series at every Lambda; the 3-D solve only checks that series.
- 2026-11-01: said the p -> 0 and p -> 1 limits are what catch a shell whose
  inner face is exposed by mistake. Those limits were checked on the formula,
  not on the solver, and p -> 0 cannot catch it: the exposed shell also tends to
  the sphere as p -> 0. The page's check is the solve against the shell
  expression at the printed p, which the exposed inner face moves by
  0.16 <!-- claim: shell_exposed_inner_face_dev --> (break table).

- 2026-12-22: said that reading eta off the sphere curve can "still be several
  percent optimistic for a pellet with corners, which is most extrudates". A round
  extrudate has edges and no corners, and the sphere curve is nearly a floor for it:
  at equal Lambda eta is up to
  0.95 <!-- claim: cyl_LD2_below_sphere_max_pct --> % below that curve at a length
  of two diameters and above it at four and six; only short pellets fall further, by
  2.6 <!-- claim: cyl_LD1_below_sphere_max_pct --> % as long as wide and
  3.9 <!-- claim: cube_below_sphere_max_pct --> % for a cube.

- 2026-12-22: said "This is Aris's claim, and the Leva shape factor proves it" of
  the sphere having the lowest eta at equal volume. The shape factor shows only that
  the sphere has the largest Lambda; the curves differ at equal Lambda, so that is no
  proof. The page now computes eta at equal volume for five shapes, and the sphere is
  the lowest at all 28 <!-- claim: equal_volume_points_sphere_lowest --> swept moduli.
- 2026-12-22: said that with the plate curve "your error is bounded by the band
  width". That holds for the fourteen shapes computed, not for every pellet: a
  stepped plate of very uneven thickness lies
  0.164 <!-- claim: stepped_plate_below_plate_curve --> below the plate curve at
  a modulus of 1.32 <!-- claim: stepped_plate_modulus -->, outside the band of
  0.1165 <!-- claim: band_all_shapes -->.
- 2026-12-27: said that Aris quantified the collapse on "the only three shapes" with closed-form answers. He also gave the
  spherical shell in closed form and five values of it at a modulus of 1.
- 2026-12-27: gave the error of the plate curve only as a difference in the effectiveness factor. As a share of the true value it is
  up to 21 <!-- claim: plate_over_cube_max_pct --> %. The opening also did not say that the wall of an open hole counts as external surface.
- 2026-12-27: the Reuse section did not say that `Pellet.eta` holds for first order only, that it takes the modulus on `a`, and that
  `bc_low=EXPOSED` opens the low end of every axis. It called `J4.7` "the same equation"; that entry has Michaelis-Menten
  kinetics and no page yet.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        Pellet and the shape catalogue
test_model.py   fast checks of model.py and one stored claim
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
data/           Aris's printed tables, each with a provenance sidecar
```
