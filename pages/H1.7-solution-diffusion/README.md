# H1.7: Wijmans–Baker solution–diffusion model

From Wijmans, J. G. & Baker, R. W., *The solution-diffusion model: a review*,
*J. Membr. Sci.* **107**(1–2) 1–21 (1995),
[doi:10.1016/0376-7388(95)00102-I](https://doi.org/10.1016/0376-7388(95)00102-I).

**In Figure 5 of Wijmans and Baker (1995) the evidence for the solution-diffusion
model is the salt flux, not the salt rejection. Over a
1.56 <!-- claim: salt_pressure_ratio -->-fold range of pressure the salt permeability
of this commercial reverse osmosis membrane rises by only
2.4 % <!-- claim: B_trend_frac -->, where salt carried along by the water would make it
2.22 <!-- claim: B_convective_ratio --> times larger. The rejection follows from the
two fluxes by a mass balance and should rise by only
0.31 <!-- claim: rejection_rise_pp --> percentage points between the markers, too
little to see on the printed figure. The water flux extrapolates to zero at
322 <!-- claim: delta_pi_psi --> psi, 28 <!-- claim: intercept_gap_psi --> psi below
the osmotic pressure the paper gives for sea water
(p = 0.02 <!-- claim: intercept_gap_p --> on the scatter of the four points,
and 0.01 <!-- claim: intercept_gap_p_offset_low --> to 0.06 <!-- claim: intercept_gap_p_offset --> for an offset of 12 psi either way in the pressures), and a salt film on the feed side does not
explain that, because the salt flux would have shown it.**

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the edited source, paired with `index.ipynb` (jupytext percent format) |
| `index.ipynb` | the page; runs in about 37 s |
| `model.py` | the feed-side film: `film_wall_ratio` (pymrm solve), `film_analytic`, `polarised_fluxes` |
| `test_model.py` | import, one film solve, one stored claim via `load_claims` |
| `data/wijmans-baker-1995-fig5.csv` | 12 markers digitised from Figure 5, reviewed |
| `meta.yaml` | page metadata, validated against `models.yaml` |

## The argument

`A` and the zero-flux intercept are fitted to the water flux alone (Eq. 37) and
`B` to the salt flux alone (Eq. 40). Rejection is then not free: the permeate concentration is fixed by
the ratio of the two fluxes, so the lower panel of Figure 5 is a **prediction**
from the two fluxes. It is a mass balance that any membrane model obeys, not an
independent test of the mechanism; what tests solution-diffusion is that the salt
flux does not depend on pressure.

Two results:

**The rejection panel cannot show whether the rejection rises with pressure as
predicted.** The prediction
is a rise of 0.31 <!-- claim: rejection_rise_pp --> percentage points across the
measured range: about 4 <!-- claim: rejection_rise_px --> px on a figure whose
printed frame line is 6 px thick. The markers sit
0.30 <!-- claim: marker_gap_min_pp --> to 0.54 <!-- claim: marker_gap_max_pp -->
percentage points above the prediction, about one line width. The curve drawn
through that panel is not Eq. 42 with the constants of the two fluxes: at 400 psi it
is drawn 8.5 <!-- claim: curve_gap_400_pp --> percentage points (read to about 1) lower than the
97.8 <!-- claim: curve_model_400_pct --> % those constants give, and no marker
supports it there.

**Concentration polarisation, assumed away in the derivation as transcribed
here, is quantified and excluded as the cause of the intercept gap.** The pymrm
film solve gives a wall enrichment of 29 <!-- claim: film_wall_50um_pct --> % for
a 50 µm boundary layer at the highest measured flux. On the water flux alone, a
98 <!-- claim: pol_delta_star_um --> µm film with a true permeability
1.8 <!-- claim: pol_A_true_ratio --> times the apparent one reproduces both the
measured slope and the fitted intercept (322 <!-- claim: delta_pi_psi --> psi
against the stated ~350). But the salt flux would follow the wall: B computed
from bulk would rise 29 % <!-- claim: pol_B_trend_pred --> across the range,
against a measured 2.4 % <!-- claim: B_trend_frac -->, 35 <!-- claim: pol_B_trend_gap_se -->
standard errors. The measured trend allows a
film of at most 13 <!-- claim: salt_delta_max_um --> µm (two standard
errors; 19 <!-- claim: salt_delta_95_um --> µm at 95 %), which moves the
intercept by 0.3 <!-- claim: salt_dpi_shift_psi --> psi. The curvature of the
water flux points the same way only weakly (p = 0.09 <!-- claim: curvature_gap_p -->
on one degree of freedom).

## The one trap

The film's wall boundary condition uses the **outward** normal, which at the
downstream face points in +x, so the rejected-salt term enters with a minus
sign. Get it wrong and the wall concentration comes out *below* bulk, salt
depleting against a membrane it cannot cross.

## Open

The fitted osmotic pressure sits 28 <!-- claim: intercept_gap_psi --> psi below
the caption's stated value, 6.6 <!-- claim: intercept_gap_se --> standard errors
of the fit (p = 0.02 <!-- claim: intercept_gap_p --> with two degrees of freedom).
An offset of the pressure axis moves the intercept one for one, and one of 12 psi,
the reading error of the pressures, gives p = 0.06 <!-- claim: intercept_gap_p_offset --> upward and 0.01 <!-- claim: intercept_gap_p_offset_low --> downward.
The caption's value is for sea water; the sodium chloride feed has a higher osmotic
pressure at the same salt mass: 396 <!-- claim: feed_osmotic_psi --> psi for 35 g/L at
25 °C, from the van 't Hoff form with the osmotic coefficient 0.92 taken as a chosen
input (the paper gives no temperature). The gap against the feed is
74 <!-- claim: feed_gap_psi --> psi. Polarisation does not explain it unless
the intrinsic B falls by 25 % <!-- claim: pol_B_fall_needed --> across the range
in exact step with the wall. The exponential of Eq. 35 and the osmotic pressure of
the permeate, which the straight line leaves out, explain about
7 <!-- claim: intercept_drop_psi --> psi; the rest stays open.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/H1.7-solution-diffusion/index.py   # after editing index.py
python scripts/run_kernels.py pages/H1.7-solution-diffusion
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/H1.7-solution-diffusion/test_model.py
```

## Corrections

- 2026-12-26: stated that the review derives its four processes "from one consequence
  of that picture" and that "the applied pressure does its work entirely by lowering the
  activity of the permeate face"; the paper names two assumptions (the fluids are in
  equilibrium with the membrane at both faces, and the pressure is uniform inside the
  membrane), and in gas permeation the pressure works at the feed face, through the
  partial pressure of the feed gas (Eqs. 47 and 50).
- 2026-12-26: stated "Two constants fitted to two curves predict the third."; three
  constants are fitted (A and the zero-flux intercept to the water flux, B to the salt
  flux), and the rejection is predicted from them.
- 2026-12-26: stated that "the markers it is checked against have no power to test it";
  the prediction lies about one line width below the markers, and the markers cannot
  show whether the rejection rises with pressure as predicted.
- 2026-12-26: stated "The intercept test (`polarisation`) is for tight membranes only";
  it can report a film on a tight membrane that has none: exact data of a tight membrane
  with no film give 39 <!-- claim: exact_tight_film_um --> µm, while the trend of B finds
  no rising trend, and with a 25 <!-- claim: exact_salt_route_um --> µm film the trend of B
  gives that film back. The salt route is the test on a membrane with a
  rejection above 0.97, when its intrinsic B does not change with pressure.
- 2026-12-26: stated "set `R_INT` to the intrinsic rejection your own `A` and `B` give";
  the intrinsic rejection is J/(J + B), which rises with the flux, and the constants of
  sodium chloride in `feed_osmotic_psi` also change with the solute.
- 2026-12-26: stated "the concentration-polarisation closure any pressure-driven
  membrane model needs" and "variable diffusivity, a reacting boundary layer, or a second
  solute all drop into the same assembly"; the film holds for one dilute solute with a
  constant diffusivity in a liquid feed, and `D` and `R_int` are scalars, so the function
  has to be changed for a varying diffusivity, a reaction or a second solute.
- 2026-12-26: stated "(p = 0.02)" for the gap of the intercept to the caption; that p
  counts only the scatter of the four points, and with an offset of 12 psi in the pressures it is
  0.01 <!-- claim: intercept_gap_p_offset_low --> to 0.06 <!-- claim: intercept_gap_p_offset -->.
- 2026-12-26: stated "a quantity plotted on an axis that spans 320 times the effect being
  tested cannot test it"; the limit on the rejection panel is the scatter and the reading
  of the markers, not the span of the axis.
- 2026-12-26: stated in the docstring of `polarised_fluxes` that the bracket holds for a
  wall ratio that is non-decreasing and at least 1; it holds for `w(0)` at most 1; the film has `w(0) = 1`.
- 2026-12-23: stated "the third panel of Figure 5" and "the first two" panels; the
  figure has two panels, the water and salt fluxes in the upper one and the rejection
  in the lower one.
- 2026-12-22: stated the zero-flux intercept as "322 +/- 7 psi" and its gap to the
  caption as "3.8 standard errors"; that standard error was the one of the ordinate at zero pressure divided by the
  slope, without the error of the slope and its covariance with the ordinate. It is
  4.3 <!-- claim: delta_pi_se_psi --> psi, the same as in simulated data sets
  (4.3 <!-- claim: delta_pi_se_mc_psi --> psi), and the gap is
  6.6 <!-- claim: intercept_gap_se --> standard errors.
- 2026-12-22: stated of the rejection panel "rejection climbs with pressure and
  flattens near 100 %, exactly as the theory says"; only the drawn curve climbs, the
  markers do not, and at 400 psi the curve lies
  8.5 <!-- claim: curve_gap_400_pp --> percentage points lower than Eq. 42 with the
  constants of the two fluxes.
- 2026-12-22: stated "At pervaporation conditions, where the permeate pressure
  approaches vacuum, the exponential must be kept."; the paper drops the exponential
  there too (Eq. 56), and the flux follows the difference of the partial vapour
  pressures (Eq. 61).
- 2026-12-22: stated that "a flux measurement alone cannot separate them", of pore
  flow and solution diffusion; that holds for the water flux of a reverse osmosis
  membrane. In rubber membranes swollen by an organic solvent the solution-diffusion
  flux levels off already below 400 psi, which the paper uses as evidence (its
  Figure 11).
- 2026-12-22: gave the permeate-side interface condition (Eq. 30) without the
  sorption coefficient; the right-hand side carries the factor K_i.
- 2026-12-22: stated in the reuse advice "Nothing else on the page is specific to
  seawater."; the intrinsic rejection 0.994 of the film model belongs to this membrane.
  With an intrinsic rejection of 0.5 a 50 µm film gives, at the highest measured flux, a wall enrichment of
  13 <!-- claim: film_wall_leaky_pct --> %, not
  29 <!-- claim: film_wall_50um_pct --> %.
- 2026-10-30: stated that concentration polarisation is ruled out as the cause
  of the intercept gap, because a film thick enough would halve the apparent
  permeability "which the data does not show"; that test held the true
  permeability at the measured slope, which is not known, and the water flux
  fixes only the product of permeability and film thickness. With the
  permeability matched to the slope, a 98 <!-- claim: pol_delta_star_um --> µm
  film reproduces slope and intercept. What excludes it is the salt flux: B
  computed from bulk would rise 29 % <!-- claim: pol_B_trend_pred --> across the
  range, against a measured 2.4 % <!-- claim: B_trend_frac -->, and the measured
  trend allows at most 13 <!-- claim: salt_delta_max_um --> µm (two standard errors;
  19 <!-- claim: salt_delta_95_um --> µm at 95 %), worth
  0.3 <!-- claim: salt_dpi_shift_psi --> psi.
- 2026-10-30: stated the wall enrichment at the highest measured flux as 25 % and
  76 % (notebook) and 23 % and 70 % (README, `meta.yaml`) for 50 and 200 µm
  films; at the highest measured flux a 50 µm film gives
  29 <!-- claim: film_wall_50um_pct --> % and a 200 µm film
  175 <!-- claim: film_wall_200um_pct --> % (100 µm:
  66 <!-- claim: film_wall_100um_pct --> %). The profile figure labelled "at the
  highest measured flux" used a flux above the highest measured one.
- 2026-10-30: stated that B shows no trend with pressure; the trend is
  2.4 % <!-- claim: B_trend_frac --> across the range (standard error
  0.8 % <!-- claim: B_trend_se_frac -->), against the
  2.22 <!-- claim: B_convective_ratio -->-fold rise a salt leak carried by the
  water would give.
- 2026-10-30: stated that the rejection markers agree with the prediction and
  "would have agreed with any prediction above 99 %"; they sit
  0.30 <!-- claim: marker_gap_min_pp --> to 0.54 <!-- claim: marker_gap_max_pp -->
  percentage points above it, about one line width.
- 2026-10-30: read the film's wall value from the last cell centre and stated
  its error against the closed form as 4.3e-4 at n = 400; on the membrane face it
  is 8.1e-5 <!-- claim: film_err_n400 -->.
- 2026-10-30: stated that a systematic error in the pressure axis would be
  amplified in the intercept; an offset moves it one for one.
