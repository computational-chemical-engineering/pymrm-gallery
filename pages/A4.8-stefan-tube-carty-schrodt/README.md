# A4.8: Stefan tube, what the Carty and Schrodt profiles decide

Acetone and methanol evaporate into a tube and diffuse up through stagnant air. Taylor and Krishna (1993)
present the experiment of Carty and Schrodt (1975) as a test of the Maxwell-Stefan equations. This page asks
what the printed points can tell apart: the Maxwell-Stefan model, the same model without the acetone-methanol
friction, and the cheaper effective-diffusivity routes the book itself prints.

- **Structures:** `S9` (implicit multicomponent flux)
- **Reference:** the experiment is Carty and Schrodt (1975), Ind. Eng. Chem. Fundam. 14, 276-278, cited and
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
  1.83 <!-- claim: D_series_t_binary -->. The verdict uses the point-paired t, the rms gap and the sign in every series. The rule was written in the build plan, with the planning numbers known; the two FAILS labels hold for any t threshold up to 4.72 <!-- claim: D_paired_t_binary --> and any gap factor up to 10.0 <!-- claim: D_gap_ratio_binary -->.
- Maxwell-Stefan without the acetone-methanol friction (0.0134 <!-- claim: D_rms_nofric -->, paired t
  -2.38 <!-- claim: D_paired_t_nofric -->), Example 8.6.1 (0.0188 <!-- claim: D_rms_eff -->) and constant Wilke
  diffusivities (0.0142 <!-- claim: D_rms_wilke -->) cannot be separated from it by these points, although
  their fluxes differ. The page never says one of them fits better. The acetone and methanol points supply the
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
