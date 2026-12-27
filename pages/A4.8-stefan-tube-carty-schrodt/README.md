# A4.8: Stefan tube, what the Carty and Schrodt profiles decide

Acetone and methanol evaporate from a liquid pool at the bottom of a tube and diffuse up
through stagnant air; a stream of gas across the top keeps the mole fraction of the vapours there at
essentially nothing. Taylor and Krishna (1993) present one of the experiments of Carty and Schrodt (1975) as
"An Experimental Test of the Maxwell-Stefan Equations". This page asks what the 20 <!-- claim: D_n_data --> composition points
of the book's re-plot of that experiment can and cannot tell apart: the Maxwell-Stefan model, the same model
without the acetone-methanol friction, and cheaper routes built on effective diffusivities.
**By the page's rule the points reject the linear profiles and the separate binary Stefan profiles (rms 0.1093 <!-- claim: D_rms_linear --> and 0.0705 <!-- claim: D_rms_binary --> in mole
fraction, against 0.0171 <!-- claim: D_rms_ms --> for Maxwell-Stefan with nothing fitted), but not the friction-free route, the book's
effective-diffusivity route (Example 8.6.1) or Wilke diffusivities: at the points these differ from Maxwell-Stefan by rms 0.0103 <!-- claim: D_curve_gap_nofric --> or
less, and the rule asks for an rms gap of at least 0.0160 <!-- claim: D_gap_threshold_nofric -->.** A separate test, the slope of the acetone/methanol
ratio along the tube, leaves the acetone-methanol friction undecided: that verdict rests on one station and on
the weights.

- **Structures:** `S9` (implicit multicomponent flux)
- **Reference:** the experiment (the book: "one of their experiments", p. 21) is Carty and Schrodt (1975), Ind. Eng. Chem. Fundam. 14, 276-278, cited and
  not read; the page uses Taylor and Krishna (1993), *Multicomponent Mass Transfer*, Wiley, Example 2.1.1,
  Example 8.6.1 and the exact-solution section between them (ISBN 0-471-57417-1)
- **Data:** the points are the book's re-plot of the profiles, read from a scan: not the published measurements
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The printed points distinguish Maxwell-Stefan from the linear and separate binary Stefan profiles under the
page's rule. The vapour-vapour interaction remains undecided.

- Maxwell-Stefan with the printed diffusivities, nothing fitted, misses the 20 <!-- claim: D_n_data --> points
  by rms 0.0171 <!-- claim: D_rms_ms -->; 1 <!-- claim: D_count_within_u_ms --> of them lies within its reading error and 5 <!-- claim: D_count_within_2u_ms --> within twice it.
- The routes without the common total flux fail the page's rule: linear profiles (rms
  0.1093 <!-- claim: D_rms_linear -->, paired t 5.05 <!-- claim: D_paired_t_linear -->) and each vapour with only
  its own Stefan flux (0.0705 <!-- claim: D_rms_binary -->, 4.72 <!-- claim: D_paired_t_binary -->).
  The points form three correlated series; with the series as the unit t is 1.88 <!-- claim: D_series_t_linear --> and
  1.83 <!-- claim: D_series_t_binary -->, and with the measuring station as the unit 5.07 <!-- claim: D_station_t_linear --> and
  4.27 <!-- claim: D_station_t_binary -->. The stations lie on one smooth profile, so none of these t values is a significance level. The verdict uses the point-paired t, the rms gap and the sign in every series. The rule was written in the build plan, with the planning numbers known; the two FAILS labels hold for any t threshold up to 4.72 <!-- claim: D_paired_t_binary --> and any gap factor up to 10.0 <!-- claim: D_gap_ratio_binary -->.
- Maxwell-Stefan without the acetone-methanol friction (0.0134 <!-- claim: D_rms_nofric -->, paired t
  -2.38 <!-- claim: D_paired_t_nofric -->), Example 8.6.1 (0.0188 <!-- claim: D_rms_eff -->) and Wilke
  diffusivities at the mean of the two end compositions (0.0170 <!-- claim: D_rms_wilke -->) lie too close to Maxwell-Stefan at the
  measuring stations for the page's rule to reject them, although their fluxes differ. The Wilke fluxes depend on where the rule is evaluated
  (the notebook's table gives the interface composition as an extra line). The page never says one of them fits better. The acetone and methanol points supply the
  separate vapour-ratio comparison.
- The friction fingerprint (the acetone/methanol ratio slope) is undecided under the page's rule, 1.72 <!-- claim: D_ratio_t_friction --> scaled standard errors from zero, and the
  label rests on station 1 and on the weights: without station 1 the same fit gives 4.85 <!-- claim: D_ratio_t_friction_no_st1 -->,
  and an equal-weight fit of all seven ratios gives 3.08 <!-- claim: D_ratio_t_friction_ols -->.
- At c_t = P/(R T), the recomputation matches 6 <!-- claim: r1_n_within --> of the 8 <!-- claim: r1_n_printed --> checked outputs from
  Examples 2.1.1 and 8.6.1 within half a unit of their last printed digit. The examples leave c_t and R
  unspecified for this calculation.

## Numerical error

On the tested grids, the two vapour fluxes and the midplane acetone mole fraction converge to their closed-form
values at about second order. The acetone flux is 3.1e-6 <!-- claim: fv_n1_relerr_nz320 --> (relative) from the closed form
on the finest grid. pymrm adds no result beyond the closed form on this page.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `closed_form.py` (exact solution, routes,
statistics), `model.py` (finite-volume tube), `test_model.py`, `data/` (printed constants, digitised points,
independent check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is
written by the notebook.

## Corrections

- 2026-12-24: the page's Wilke flux gaps, quoted in "The profile fit does not follow the flux error" and in the
  finding, were those of Wilke diffusivities evaluated at the interface composition, which only a docstring of
  `closed_form.py` said. The book assumes a constant effective diffusivity at a suitably averaged composition
  (p. 205) without naming the average there; the page now takes the arithmetic mean of the two end compositions. There the
  Wilke flux gaps are less than half as large, and the Wilke profiles have rms 0.0170 <!-- claim: D_rms_wilke -->; the
  interface result stays in the notebook as an extra line.
- 2026-12-24: the page's `route_set` returned friction-free and separate-binary routes for any top composition
  without a warning; both are valid only for zero vapour fractions at the top, and now raise a `ValueError` otherwise.
- 2026-12-24: the page stated "What the page adds to the book is the comparison: the six routes on the points". The
  book already draws two of the six routes on these points (Figures 2.5 and 8.11) and finds both good; the page adds
  the other four routes on the points, one verdict rule for all, and the sensitivities.
- 2026-12-26: the page said that the points "cannot separate" Maxwell-Stefan from the friction-free route, from the
  book's effective-diffusivity route and from Wilke diffusivities. The rms gap that the rule asks for is larger than
  the distance between each of these curves and the Maxwell-Stefan curve at the points, so at these
  stations and with these reading errors the rule cannot reject them, whatever mole fractions were read. NOT SEPARABLE
  says that the curves are too close for the rule; it is not a test that these routes passed.
- 2026-12-26: the reuse advice for another top composition named `ms_profile_aug` without `inv12`; with the friction
  left in, the profile of a friction-free flux ends at a wrong composition without an error. The advice passes
  `inv12=0.0` to both calls, and `ms_profile_aug` raises a `ValueError` when its fluxes do not reach the top composition.
- 2026-12-26: the reuse advice for another ternary system left out `c_t`, an input of its own to which the fluxes are
  proportional. The advice for another tube named one starting guess for the flux solver; at low interface air
  fractions a second guess is advised, and the search window of `eff_fluxes` is named with that of `route_set`.
