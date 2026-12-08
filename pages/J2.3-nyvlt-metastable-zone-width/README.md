# J2.3: Nyvlt's three-rate line, does its slope measure the nucleation order?

Nyvlt (1968) reads the nucleation order m off the slope of log b against log Dt_max, measured at three cooling rates (Eq. 16). The paper prints no table and no fitted number. This page proves that Eq. (16) follows exactly from Eqs. (11) to (15), then asks what the slope measures in a batch cooling model of its own that removes the nucleated mass, for two detection rules of its own (a nucleus count and the supersaturation peak), and what three rates can resolve.

- **Structures:** `S1` (batch initial-value problem in time, closed moments)
- **Reference:** J. Nyvlt, J. Crystal Growth 3-4, 377-383 (1968), doi 10.1016/0022-0248(68)90179-6, read in full from the page images. Mullin and Mersmann were not consulted.
- **Data:** none used (the paper prints no table; Figures 2 to 10 are cited, not read); independent check values with a provenance sidecar
- **Status:** planned in `models.yaml` until the maintainers publish it
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Eq. (16) follows exactly from Eqs. (11) to (15), but in a batch cooling model that removes the nucleated mass the two premises never hold together (min(R11, R15) is at most Pi_4 = 0.764 <!-- claim: r2_Pi_m4 --> at every event of the page's grids), so the slope of the three-rate line is not m: at m = 4 <!-- claim: chosen_m -->, g = 1 <!-- claim: chosen_g --> it is m + 1 (5.001 <!-- claim: r2_m_app_nref1e-4 --> at one count threshold of the grid) for a nucleus-count detection before depletion, and from 3.598 <!-- claim: r3_m_app_gref1e-6 --> at the grid's smallest growth down to (m + 3g + 3)/4 = 2.5 <!-- claim: r3_growth_limit_exponent --> for the supersaturation peak as growth becomes dominant; with less growth the peak slope rises slowly toward m, inside the three-rate interval below gam_ref = 4.8e-8 <!-- claim: r3_gref_enter_ci -->. At a 2 % <!-- claim: chosen_sigma --> error on Dt_max a three-rate fit tells m from m + 1 only below m* = 5.986 <!-- claim: r4_mstar -->.**

- All 12 <!-- claim: r4_outside_ci_count --> model values of m_app on the page's grids (five count, seven peak) lie outside the confidence interval of a three-rate fit at m = 4 (lower end 3.651 <!-- claim: r4_ci_lo -->); the nearest is 0.053 <!-- claim: r4_ci_margin --> outside.
- This is a result for the page's model and its two chosen detection rules: the paper defines no detection rule, so the page does not say which one its measurements follow. No salt is judged and nothing is read from Figures 2 to 10.

## Limits

The model, the detection rules, the three cooling rates, m, g and the error of Dt_max are the page's choices (labelled CHOSEN on the page); the paper prints none of them. The page records one miss of a planned window: the no-depletion count at the planned Richardson levels (V1) misses its window, and the measurement is printed on the page. Misprints and unnumbered items of the paper (the unnumbered Eq. 5, "more that 25", the p. 382 ratio printing k for k_f) are listed on the page with their evidence.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the batch model, Crank-Nicolson with `pymrm.newton`, Hermite events), `closed_form.py` (second routes: closed forms, quadratures, scipy marches, Monte Carlo), `test_model.py`, `data/check_values.csv` with its sidecar, `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
