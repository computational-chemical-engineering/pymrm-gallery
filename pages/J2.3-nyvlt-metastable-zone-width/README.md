# J2.3: Nyvlt (1968): nucleation order from the metastable zone width

**Nyvlt (1968) cools a solution at three rates, measures the undercooling at which the first crystals appear, and takes the slope of log cooling rate against log undercooling as the nucleation order m.
In this page's batch cooling model, where the true order is 4 <!-- claim: chosen_m --> and the growth rate is proportional to the supersaturation, that slope depends on what is taken as the appearance of crystals and on how fast they grow.
For a fixed number of nuclei without growth it is 5.000 <!-- claim: r2_m_app_nref1e-6 --> at the smallest number tried and 7.896 <!-- claim: r2_m_app_nref1 --> at the largest.
For the moment at which the supersaturation peaks it is 3.598 <!-- claim: r3_m_app_gref1e-6 --> at the slowest growth on the page's grid and falls to 2.5 <!-- claim: r3_growth_limit_exponent --> as growth becomes dominant.
With one measurement per rate and an error known to be 2 % <!-- claim: chosen_sigma -->, the 95 % interval of such a fit leaves out m + 1 in 95 % of the experiments only for m up to 4.29 <!-- claim: r4_m95 -->.**

- **Structures:** `S1` (batch initial-value problem in time, closed moments)
- **Reference:** J. Nyvlt, J. Crystal Growth 3-4, 377-383 (1968), doi 10.1016/0022-0248(68)90179-6, read in full from the page images. Mullin and Mersmann were not consulted.
- **Data:** none used (the paper prints no table; Figures 2 to 10 are cited, not digitised); independent check values with a provenance sidecar
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Findings

- Nyvlt obtains the line, Eq. (16), by combining Eqs. (12) to (15) (p. 380). This page notes the condition that this needs (dc/dt of Eq. 14 equal to dc_s/dt of Eq. 15) and checks the algebra. In the page's batch model, which removes the nucleated mass, Nyvlt's two premises never hold together: nucleation rate equal to supersaturation rate (Eq. 11), and supersaturation equal to the solubility slope times the undercooling (Eq. 15). At every detection event of the page's grids at least one of the two ratios is at most 0.764 <!-- claim: r2_Pi_m4 --> instead of 1.
- Nucleus count: without depletion the slope is m + 1. With depletion and no growth it rises with the counted number (scaled mass of the counted nuclei `n_ref`, 1e-6 to 1): 5.001 <!-- claim: r2_m_app_nref1e-4 --> at `n_ref` = 1e-4 and 5.274 <!-- claim: r2_m_app_nref1e-1 --> at 0.1. With growth on (`gam_ref` = 1: growth during one time scale of the model equals the birth size, at the middle cooling rate) the latter becomes 5.919 <!-- claim: r3_m_app_count_growth -->.
- Supersaturation peak: the limit at dominant growth is (m + 3g + 3)/4, with g = 1 <!-- claim: chosen_g --> the growth order. With less growth than on the grid the slope rises slowly toward m and enters the 95 % interval of a three-rate fit below `gam_ref` = 4.8e-8 <!-- claim: r3_gref_enter_ci -->.
- All 12 <!-- claim: r4_outside_ci_count --> model slopes on the page's grids (five count, seven peak) lie outside the 95 % interval of a three-rate fit evaluated at the expected slope for m = 4 (lower end 3.651 <!-- claim: r4_ci_lo -->); the nearest is 0.053 <!-- claim: r4_ci_margin --> outside.
- The 2 % is the page's choice for one measurement per rate, and the interval takes it as known; an interval computed from the scatter of the three points themselves (one degree of freedom) is usually much wider and leaves m + 1 out in fewer experiments. With a known 2 % <!-- claim: chosen_sigma --> error the fit tells m from m + 1 in half of the experiments at m = 5.986 <!-- claim: r4_mstar -->, with a known 5 % at m = 3.62 <!-- claim: r4_mstar_sigma5 -->.

## Limits

This is a result for the page's model and its two chosen detection rules: the paper records the first appearance of crystals without a quantitative threshold, so the page leaves open which rule its measurements follow. The paper adds a caution about the meaning of m: "a concrete physical meaning should not be ascribed to these nucleation parameters" (p. 379). It states Eq. (11) for "a limited period during which it is possible to neglect the growth of just formed crystals" (p. 379); the slopes near 2.5 belong to growth outside that condition. The model, the detection rules, the three numerical cooling rates, m, g and the error of Dt_max are the page's choices (labelled CHOSEN on the page). The paper gives no measurement error in numbers; Figures 2 to 5 plot several measurements per rate (Figure 3 pools 30 to 70 °C), whose scatter it does not quantify, and r independent repeats divide the error by the square root of r. No salt is judged and no data point is read from Figures 2 to 10. The three rates were set by eye near the marker rows on the b axes of Figures 2 to 5, and with a narrower span not all 12 slopes lie outside the interval (break table).

The page records one miss of a planned window: the count without depletion, at the planned step sizes, against its closed form (V1); the measurement is printed on the page. Misprints and unnumbered items of the paper (the unnumbered Eq. 5, "more that 25", the p. 382 ratio printing k for k_f) are listed on the page with their evidence.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the batch model, Crank-Nicolson with `pymrm.newton`, Hermite events), `closed_form.py` (second routes: closed forms, quadratures, scipy marches, Monte Carlo), `test_model.py`, `data/check_values.csv` with its sidecar, `meta.yaml`. The agreement file `agreement.json` is written by the notebook.

## Corrections

- 2026-12-23. The page said "To adapt: change `m`, `g` and the grids in `CONST`, or add a detection rule as another event function of the state." The marches do not read `m` and `g` from `CONST`: they need `ph=dict(m=..., g=...)`, without which a model of m = 6, g = 2 was marched at m = 4, g = 1. The grids of thresholds and growth groups are `N_REF` and `GAM_REF`, not entries of `CONST`, and an unknown detection rule returned the supersaturation peak; it raises an error.
- 2026-12-23. The page said that at a `2` % "error a three-rate fit tells m from m + 1 only below m* =" `5.986`. At m* the 95 % interval, with the error known, leaves m + 1 out in half of the experiments; it does so in 95 % of them up to m = 4.29 <!-- claim: r4_m95 -->.
