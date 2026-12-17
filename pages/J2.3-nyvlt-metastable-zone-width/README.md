# J2.3: Nyvlt's three-rate line, does its slope measure the nucleation order?

Nyvlt (1968) reads the nucleation order m off the slope of log b against log Dt_max, measured at three cooling rates (Eq. 16). The paper prints no table and no numerical fits for individual substances. This page proves that Eq. (16) follows exactly from Eqs. (11) to (15) when the two concentration derivatives are identified, then asks what the three-rate apparent order measures in a batch cooling model of its own that removes the nucleated mass, for two detection rules of its own (a nucleus count and the supersaturation peak), and what three rates can resolve.

- **Structures:** `S1` (batch initial-value problem in time, closed moments)
- **Reference:** J. Nyvlt, J. Crystal Growth 3-4, 377-383 (1968), doi 10.1016/0022-0248(68)90179-6, read in full from the page images. Mullin and Mersmann were not consulted.
- **Data:** none used (the paper prints no table; Figures 2 to 10 are cited, not digitised); independent check values with a provenance sidecar
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**With the two concentration derivatives identified, Eq. (16) follows exactly from Eqs. (11) to (15). In the page's batch model the two premises never hold together (min(R11, R15) is at most Pi_4 = 0.764 <!-- claim: r2_Pi_m4 --> at every event of the page's grids). At m = 4 <!-- claim: chosen_m -->, g = 1 <!-- claim: chosen_g --> the three-rate slope of a nucleus count is m + 1 without depletion and 5.001 <!-- claim: r2_m_app_nref1e-4 --> with depletion at the count threshold of verdict (a). The peak slope is 3.598 <!-- claim: r3_m_app_gref1e-6 --> at the grid's smallest growth and falls to the limit (m + 3g + 3)/4 = 2.5 <!-- claim: r3_growth_limit_exponent --> as growth becomes dominant; with less growth it rises slowly toward m, inside the three-rate interval below gam_ref = 4.8e-8 <!-- claim: r3_gref_enter_ci -->. At a 2 % <!-- claim: chosen_sigma --> error a three-rate fit tells m from m + 1 only below m* = 5.986 <!-- claim: r4_mstar --> (upper interval limit at the expected slope).**

- All 12 <!-- claim: r4_outside_ci_count --> model values of m_app on the page's grids (five count, seven peak) lie outside the three-rate interval evaluated at the expected slope for m = 4 (lower end 3.651 <!-- claim: r4_ci_lo -->); the nearest is 0.053 <!-- claim: r4_ci_margin --> outside.
- This is a result for the page's model and its two chosen detection rules: the paper records the first appearance of crystals without specifying a quantitative threshold, so the page leaves its correspondence to these rules open. No salt is judged and no data point is read from Figures 2 to 10.

## Limits

The model, the quantitative detection rules, the three numerical cooling rates, m, g and the error of Dt_max are the page's choices (labelled CHOSEN on the page). The page records one miss of a planned window: the no-depletion count at the planned Richardson levels (V1) misses its window, and the measurement is printed on the page. Misprints and unnumbered items of the paper (the unnumbered Eq. 5, "more that 25", the p. 382 ratio printing k for k_f) are listed on the page with their evidence. The three rates were set by eye near the marker rows on the b axes of Figures 2 to 5; no value is digitised, and a narrower span changes verdict (e) (break table).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the batch model, Crank-Nicolson with `pymrm.newton`, Hermite events), `closed_form.py` (second routes: closed forms, quadratures, scipy marches, Monte Carlo), `test_model.py`, `data/check_values.csv` with its sidecar, `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
