# A3.4: Wakao and Funazkri, particle-fluid mass transfer in packed beds

`Sh = 2 + 1.1 Sc^(1/3) Re^0.6`, from Wakao, N. & Funazkri, T., *Chemical
Engineering Science* **33**(10) 1375-1384 (1978),
[doi:10.1016/0009-2509(78)85120-3](https://doi.org/10.1016/0009-2509(78)85120-3).

**Wakao and Funazkri's `Sh = 2 + 1.1 Sc^(1/3) Re^0.6` is published packed-bed data analysed
again with a larger axial dispersion coefficient and an assumed limit `Sh = 2`. For a gas at low
`Re` this raises `Sh` several times over the plug-flow value; for a water-like liquid at
`Re >= 3` it changes `Sh` by at most 1.39 % <!-- claim: liquid_correction_max_all_Ldp -->. The
older gas correlation of Petrovic and Thodos, corrected in the same way, comes within
1.67 % <!-- claim: eq11_reanalysed_vs_eq12_mean_abs_dev_logRe --> of it on average for
`100 <= Re <= 900` (ten particle layers, voidage fitted to the paper's Figure 2), but goes from too
low to too high at `Re = 10`. The digitised liquid data return the printed 1.1 when the exponent is
held at 0.6. Use the correlation with the paper's dispersion coefficient, not with plug flow or a
tracer's.**

The paper measures nothing: it takes thirty-five years of published packed-bed
mass-transfer data, most of it inverted without axial dispersion, and inverts it again
with its own dispersion coefficient. The page rebuilds that re-analysis, and tests the
two fitted constants against the digitised figure they were fitted on.

> **Status of the data.** Both figure extractions are pending maintainer review;
> each sidecar's `review` block records what was asked. Figure 2's marker
> identifications were confirmed on 2026-08-02 (*"mostly symbols are identified
> well, but often the marker is off centre"*); the shape-fit re-centring that
> followed, the markers it added, and the whole of Figure 3 have not been reviewed.
> Results 1 to 3 use no digitised marker; the bed voidage of results 2 and 3 is fitted
> to the eq. (11) line drawn in Figure 2.

- **Structures:** `S3` (steady 1-D convection-diffusion-reaction, Danckwerts)
- **Source of the page:** `index.py` (paired with `index.ipynb`); the bed model,
  its closed form, the dispersion laws, the inversion and the three correlations
  in `model.py`, tested by `test_model.py`. The figure analysis and the break
  table stay in the notebook.
- **Runtime:** about 75 s, most of it the bin bootstrap rerun under the break
  table's defects.

## Contents

| file | what it is |
| --- | --- |
| `data/wakao-funazkri-1978-fig2.csv` | Figure 2, gas phase: one row per marker position ever recorded (crosshair pass and shape-fit pass), so the re-centring is a paired sample; group by `marker_id` |
| `data/wakao-funazkri-1978-fig3.csv` | Figure 3, liquid phase, `(Sh-2)/Sc^(1/3)` against `Re`: the data alpha and beta were fitted on. One marker set per erasure-band half-width; `band_hw == 5` is the shipped set, the rest the systematic uncertainty |
| `data/wakao-funazkri-1978-fig3-line.csv` | the correlation Figure 3 draws inside itself, traced from its own ink: a calibration control whose answer is known |
| `data/wakao-funazkri-1978-parameters.csv` | every constant read off 600 dpi page renders, plus both figures' axis calibrations, so the page converts pixels itself |

Each CSV has a `.meta.yaml` provenance sidecar with the source page, the figure,
the method and the reading precision. Read the figure sidecars before using
those files: they record what each extraction is known to miss, and for Figure 3
which direction the recall loss biases a refit.

## What the page shows

1. **What eq. (2) adds to `Pe = 2`.** Both share the convective term, so
   `D_ax(eq. 2) / D_ax(Pe = 2) = 1 + 40/(Sc Re)`,
   which doubles the dispersion coefficient at `Sc Re` = 40 <!-- claim: dax_double_ScRe -->:
   `Re` = 66.7 <!-- claim: dax_double_Re_gas --> for a gas and
   0.04 <!-- claim: dax_double_Re_liquid --> for a liquid. This ratio does not give the
   paper's first conclusion, which compares eq. (2) with `D_ax = 0`: for a gas at
   `Re = 1000` and `L/d_p = 5` the ratio is 1.07 <!-- claim: dax_ratio_gas_Re1000 --> and `Sh/Sh'`
   is still 1.15 <!-- claim: gas_correction_Re1000_Ldp5 -->. The liquid data hardly move because
   `Sh/(Sc Re)` is small: at `Re = 3` the correction is
   1.26 % <!-- claim: liquid_correction_Re3_Ldp5 --> with eq. (2) and
   1.24 % <!-- claim: liquid_correction_Re3_Ldp5_pe2 --> with `Pe = 2` alone.
2. **The liquid correction is small.** For a water-like liquid
   (`Sc = 1000`) the largest `Sh/Sh'` correction over `3 <= Re <= 10^4` is
   1.33 % <!-- claim: liquid_correction_max --> at `L/d_p = 10` and
   1.39 % <!-- claim: liquid_correction_max_all_Ldp --> at most for `L/d_p` up
   to `100`, both at the low end of the range. For acetone (`Sc = 160`, the low end of its range in the paper's Table 2) it would be up to
   5.2 % <!-- claim: liquid_correction_max_acetone --> if those runs reach `Re = 3`; the table prints
   one range of `Re` for acetone, n-butyl alcohol and benzene together. For a gas at `Re = 3` and
   `L/d_p = 5` it is a factor 6.92 <!-- claim: gas_correction_Re3_Ldp5 -->.
3. **The paper's own recalculation, redone from printed algebra.** Pushing
   Petrovic and Thodos' eq. (11) through eq. (7) twice (at their `Pe = 2`, then
   with eq. (2)) returns eq. (12) to 1.67 % <!-- claim: eq11_reanalysed_vs_eq12_mean_abs_dev_logRe -->
   on average over `100 <= Re <= 900` with the voidage fitted to Figure 2
   (5.4 % <!-- claim: eq11_vs_eq12_mean_abs_dev --> without the correction), and to
   4.48 % <!-- claim: eq11_reanalysed_vs_eq12_worst --> at worst, for `L/d_p = 10`; at `Re = 10` it overshoots by
   55 % <!-- claim: eq11_reanalysed_dev_Re10_Ldp5 --> for `L/d_p = 5` and
   97 % <!-- claim: eq11_reanalysed_dev_Re10_Ldp40 --> for `L/d_p = 40`, at `Re = 30` by
   11 % <!-- claim: eq11_reanalysed_dev_Re30_Ldp5 --> and 22 % <!-- claim: eq11_reanalysed_dev_Re30_Ldp40 -->.
   Over the whole stated range of eq. (11), `3 <= Re <= 900`, the mean deviation at
   `L/d_p = 10` is 44 % <!-- claim: eq11_reanalysed_vs_eq12_mean_abs_dev_Re3_900 -->, against
   24 % <!-- claim: eq11_vs_eq12_mean_abs_dev_Re3_900 --> without the correction. The
   agreement above `Re = 100` depends on the fitted voidage `0.40`:
   2.9 % <!-- claim: eq11_reanalysed_mean_abs_dev_eps_lo --> at `0.39` and
   4.8 % <!-- claim: eq11_reanalysed_mean_abs_dev_eps_hi --> at `0.42`; at each of these voidages the correction still lowers the deviation. It does not single out
   `E0/D_v = 20`: `E0/D_v = 25` gives 1.4 % <!-- claim: eq11_reanalysed_mean_abs_dev_E0_hi -->.
   Changing the bed height from
   `L/d_p = 10` to `40` moves the mean deviation over `100 <= Re <= 900` by
   0.24 % <!-- claim: eq11_reanalysis_Ldp_effect_mean --> of eq. (12).
4. **The constants against the data they were fitted on.** Hold beta at the
   printed value and the 182 <!-- claim: n_fig3_markers --> Figure 3 markers
   return alpha = 1.10 <!-- claim: refit_liquid_alpha_beta_fixed --> with an independent-error standard error of
   0.02 <!-- claim: refit_liquid_alpha_beta_fixed_se -->, so the digits beyond the second carry no
   information; across
   every erasure band and both axis calibrations it stays between
   1.098 <!-- claim: refit_liquid_alpha_beta_fixed_logmetric_lo --> and
   1.118 <!-- claim: refit_liquid_alpha_beta_fixed_logmetric_hi -->, and between
   1.007 <!-- claim: refit_liquid_alpha_beta_fixed_grid_lo --> and
   1.118 <!-- claim: refit_liquid_alpha_beta_fixed_grid_hi --> once the estimator
   is varied too. The free alpha over the same choices runs from
   1.05 <!-- claim: refit_liquid_alpha_free_grid_lo --> to
   1.46 <!-- claim: refit_liquid_alpha_free_grid_hi -->. The stability is no evidence for the
   printed beta: across the bands alpha moves
   1.5 % <!-- claim: alpha_band_spread_beta_printed --> at beta = `0.6` and only
   0.5 % <!-- claim: alpha_band_spread_beta_below --> at `0.55`. The page does not claim the
   printed constants are wrong. The gas markers do not fix the limit `Sh = 2`: a power
   law without it has 0.999 <!-- claim: gas_rss_powerlaw_over_eq12_form --> times the residual sum
   of squares.

## Agreement

| Check | Result |
|---|---|
| pymrm solve of eq. (4) against eq. (7), ladder of 200 to 3200 cells | observed orders 1.00 <!-- claim: pymrm_order_min --> to 1.03 <!-- claim: pymrm_order_max -->, first-order upwind; 0.00214 <!-- claim: pymrm_vs_eq7_n1600 --> at 1600 cells; the extrapolated value below 1e-5 <!-- claim: pymrm_vs_eq7_richardson --> from eq. (7) |
| the re-analysis on the pymrm solve instead of eq. (7) | below 1e-3 <!-- claim: reanalysis_route_gap --> from the eq. (7) route |
| eq. (7) to eq. (8) as `Pe_L` grows | `ln(theta_7/theta_8) Pe_L / N^2` = 0.99995 <!-- claim: eq7_eq8_rate --> at `Pe_L = 1e5`, limit `1` |
| eq. (11) against the stagnant floor `Sh = 2` | crosses it at `Re` = 4.59 <!-- claim: eq11_crosses_sh2_Re --> |
| eq. (12) against the 79 <!-- claim: n_fig2_markers --> Figure 2 gas markers | mean absolute deviation 27.2 % <!-- claim: eq12_vs_fig2_mean_abs_dev -->, bias +9.7 % <!-- claim: eq12_vs_fig2_bias --> with a standard error of 3.6 % <!-- claim: eq12_vs_fig2_bias_se --> |
| eq. (11) against the same markers | mean absolute deviation 28.7 % <!-- claim: eq11_vs_fig2_mean_abs_dev -->, bias -3.1 % <!-- claim: eq11_vs_fig2_bias --> with a standard error of 3.9 % <!-- claim: eq11_vs_fig2_bias_se -->: no worse than eq. (12) on average |
| eq. (12) against the Figure 3 liquid markers | mean absolute deviation 17.6 % <!-- claim: eq12_vs_fig3_mean_abs_dev -->, bias +2.3 % <!-- claim: eq12_vs_fig3_bias --> with a standard error of 1.6 % <!-- claim: eq12_vs_fig3_bias_se --> |
| the trend the paper claims for Figure 2, which separates the two | from `Re < 30` to `Re > 300` eq. (11)'s bias changes 39 points <!-- claim: fig2_span_difference --> more than eq. (12)'s, marker-bootstrap `95 %` interval 30 points <!-- claim: fig2_span_difference_ci_lo --> to 51 points <!-- claim: fig2_span_difference_ci_hi -->; the ratio, 3.5 <!-- claim: fig2_span_ratio_eq11_over_eq12 -->, is not resolved, since eq. (12)'s own change may be zero |
| Figure 3's drawn line, refitted from its own ink | 1.107 <!-- claim: fig3_drawn_line_alpha_skew --> / 0.598 <!-- claim: fig3_drawn_line_beta_skew --> with the skew-corrected calibration, 1.126 <!-- claim: fig3_drawn_line_alpha_flat --> / 0.595 <!-- claim: fig3_drawn_line_beta_flat --> without |
| free log-log fit of Figure 3 | alpha 1.344 <!-- claim: refit_liquid_alpha -->, beta 0.5496 <!-- claim: refit_liquid_beta -->; bin-bootstrap `95 %` interval of alpha 1.04 <!-- claim: refit_liquid_alpha_cluster_ci_lo --> to 1.53 <!-- claim: refit_liquid_alpha_cluster_ci_hi -->, which contains the printed value; that of beta, 0.508 <!-- claim: refit_liquid_beta_cluster_ci_lo --> to 0.599 <!-- claim: refit_liquid_beta_cluster_ci_hi -->, stops just short of `0.6` |
| the printed pair tested jointly | not rejected at the 5 % level with the bin bootstrap (p = 0.08 <!-- claim: refit_liquid_joint_p_cluster -->), rejected with independent errors (F = 15.7 <!-- claim: refit_liquid_joint_F_iid --> on `(2, 180)` degrees of freedom); the bootstrap is the better model, since markers of one laboratory share an offset, but its p value depends on the bin width, so it does not confirm the pair |
| its error model | quadratic term at ordinary t = 5.0 <!-- claim: refit_liquid_quadratic_term_z --> on 179 <!-- claim: refit_liquid_quadratic_dof --> degrees of freedom; bin-bootstrap standard error 2.5 <!-- claim: refit_liquid_cluster_se_inflation_alpha --> times the ordinary one |

Deviations are `(model - measured)/measured`.

## What pymrm adds

The bed model as a solved boundary-value problem: pymrm discretises eq. (4) with
Danckwerts conditions on the outward normal, reads the outlet through the same
condition, and on a grid ladder shows that the paper's eq. (7) is its solution.
The page's inversions run on eq. (7), which is exact; result 3 runs the
re-analysis on the pymrm solve as well, with the same root finder, and the two
agree to the discretisation error. That route is what a bed model with no closed
form would need. The correlation and the figure statistics owe pymrm nothing.

## Reusing this

**The reusable object is the bed model, not the correlation.** `theta_pymrm`
solves eq. (4) in `(N, Pe_L)` only, so it applies unchanged to any closed vessel with a
linear sink: a first-order catalytic bed, or an irreversible adsorber long before
saturation (a steady sink gives no breakthrough).
`theta_eq7` is its analytical solution and a free regression test.

**`Sh_of_theta` converts between dispersion assumptions.** Every packed-bed
transfer coefficient carries one; pre-1978 correlations and modern ones are
usually not the same quantity. The conversion needs the bed height `L/d_p` and the
voidage of the experiment.

**Use eq. (12) with the paper's dispersion coefficient.** Conclusion 3 of the paper asks
for eq. (1), in which the stagnant term E0 depends on the intraparticle diffusivity and
the Juttner (Thiele) modulus. Eq. (2), `E0/D_v = 20`, is its value for transfer
controlled at the particle surface (evaporation, dissolution, a very fast reaction). For
a slower reaction in a porous pellet take E0 from the chart of Wakao et al. (ref. 1 of
the paper), which this page does not reproduce. Pairing eq. (12) with `D_ax = 0`, or with the inert-tracer coefficient of eq. (3), for a
surface-controlled system puts back the error it was built to remove.

## Corrections

- 2026-11-09: said "the liquid-phase correction never exceeds 1.33 % over `3 ≤ Re ≤ 10⁴`".
  That maximum was computed at one bed length, `L/d_p = 10`, where it is
  1.33 % <!-- claim: liquid_correction_max -->; the bed length is swept, not
  known, and the maximum grows with it, to 1.39 % <!-- claim: liquid_correction_max_all_Ldp -->
  at `L/d_p = 100`.
- 2026-11-09: said "Below Re ~ 50 for a gas the inversion is ill conditioned".
  Where a gas bed saturates depends on its length. With an outlet resolution of
  `1e-3`, a bed obeying eq. (12) saturates below `Re` = 85.0 <!-- claim: gas_saturation_Re_Ldp10 -->
  at `L/d_p = 10`, and nowhere in `3 <= Re <= 10^4` at `L/d_p = 5`.
- 2026-11-09: described the break table's first column as "The metric of check 1: pymrm's outlet against eq. (7), after one Richardson step."
  It was the error of the 1600-cell solve with no extrapolation,
  0.00214 <!-- claim: pymrm_vs_eq7_n1600 -->; the extrapolated value is below
  1e-5 <!-- claim: pymrm_vs_eq7_richardson --> from eq. (7).
- 2026-11-09: said that with eq. (4) discretised "the closed form becomes a check on the solver rather than the method".
  Every inversion, correction factor and re-analysis on the page ran on eq. (7),
  the closed form. pymrm validates eq. (7), and result 3 now also runs on the
  pymrm solve, below 1e-3 <!-- claim: reanalysis_route_gap --> from the eq. (7)
  route.
- 2026-11-09: said "The free α over the same choices runs 1.05 to 1.47".
  The largest value is 1.4648 <!-- claim: refit_liquid_alpha_free_grid_hi -->, so the range is 1.05 <!-- claim: refit_liquid_alpha_free_grid_lo -->
  to 1.46 <!-- claim: refit_liquid_alpha_free_grid_hi -->.
- 2026-11-09: the Figure 2 sidecar said "12 of the 81 scored below that". In the file 16 <!-- claim: n_crosshair_kept --> of the 81 <!-- claim: n_paired --> paired markers score below the cut and keep the crosshair; 65 <!-- claim: n_recentred --> were re-centred.

- 2026-12-22: said eq. (11) re-analysed returns eq. (12) "over `100 <= Re <= 900`, nothing
  fitted", and that this is where "both correlations are inside their stated ranges". The
  bed voidage is fitted to a line of Figure 2, and both correlations are stated from
  `Re = 3`. The corrected eq. (11) is closer to eq. (12) than the uncorrected one from `Re = 30`
  to `300` and overshoots it at low `Re`, at `Re = 10` by
  55 % <!-- claim: eq11_reanalysed_dev_Re10_Ldp5 --> for `L/d_p = 5`; over `100 <= Re <= 900`
  eq. (11) is within 5.4 % <!-- claim: eq11_vs_eq12_mean_abs_dev --> of it on average without the
  correction.
- 2026-12-22: said "The whole paper is one ratio" and "That predicts both halves of the
  paper's first conclusion". The ratio compares eq. (2) with `Pe = 2`; the conclusion
  compares it with `D_ax = 0`, where the convective term counts as well.
- 2026-12-22: said that the printed pair is not rejected by Figure 3, and gave the stability of
  alpha at fixed beta as the result. The verdict depends on the error model, and the stability is
  no evidence for `0.6`: it is higher at `0.55`.
- 2026-12-22: said that the liquid correction is small everywhere in the range. That was computed
  for `Sc = 1000` only.
- 2026-12-22: said "Use eq. (12) with eq. (2), never on its own" and gave it as conclusion 3 of
  the paper. That conclusion asks for eq. (1), whose stagnant term depends on the
  intraparticle diffusivity and the Juttner modulus; eq. (2) is its value for transfer
  controlled at the particle surface.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: every dataset is a committed CSV in `data/`.
