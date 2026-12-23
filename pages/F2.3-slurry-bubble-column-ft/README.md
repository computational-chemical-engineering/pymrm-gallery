# F2.3: Slurry bubble column for Fischer–Tropsch synthesis

From Maretto, C. & Krishna, R., *Modelling of a bubble column slurry reactor for
Fischer–Tropsch synthesis*, *Catalysis Today* **52**(2–3) 279–289 (1999),
[doi:10.1016/S0920-5861(99)00082-6](https://doi.org/10.1016/S0920-5861(99)00082-6).

**Maretto and Krishna's model of a 7 m Fischer–Tropsch slurry column, at 240 °C, 30 bar
and 30 vol % solids in the slurry, converts 93.5 % <!-- claim: conversion_U012 --> of the
syngas at a gas velocity of 0.12 m/s and 65.8 % <!-- claim: conversion_U040 --> at
0.40 m/s, where the authors' own curve (their Figure 6) shows 92 % <!-- claim: fig6_reading_eps_s_030_U012 --> and
62 % <!-- claim: fig6_reading_eps_s_030_U040 -->. It does so only with their use of the
kinetics: the printed rate prefactor divided by 10⁶, and a rate that was measured as moles
of CO plus H₂ entered as moles of CO, which is three times the measured activity. With the
rate as measured the same column converts 73.1 % <!-- claim: conversion_a-3_syngas_U012 --> and
24.3 % <!-- claim: conversion_a-3_syngas_U040 -->. At 35 vol % solids the model follows the
authors' curve within 0.3 percentage points <!-- claim: fig6_absdev_max_eps_s_035 -->; at lower solids it
lies above it, by up to 13.5 percentage points <!-- claim: fig6_dev_max_eps_s_020 --> at 20 vol %,
for a reason this page does not find. Every reactor comparison is model against model.**

- **Structures:** `S7` (multiphase coupling), `S8` (reactor plus transport)
- **Runtime:** about 20 s.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | `hydrodynamics` (eqs. 6 to 11), `kinetics` and `rate` (eqs. 1 to 3), `Operating` (one operating point), `SlurryColumn` (the reactor on pymrm operators, one `newton` solve with an exact Jacobian) and `reactor_ode` (the independent ODE route) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/maretto-krishna-1999-fig2.csv` | Figure 2: 115 <!-- claim: data_rows --> rows, 95 <!-- claim: data_resolved --> resolved markers and 20 <!-- claim: data_cluster --> detections in the merged cluster at the origin, reviewed, plus its provenance sidecar |
| `data/maretto-krishna-1999-fig6-reads.csv` | the authors' simulated conversions, read from Figure 6, plus sidecar |
| `data/maretto-krishna-1999-fig3-038m.csv` | measured holdup in the 0.38 m column of Figure 3, plus sidecar |

## Three points where the printed paper cannot be used as it stands

1. **Eq. 2's prefactor** is printed as 8.8533 × 10³ mol/(s·kg_cat·bar²). That
   makes the rate at the feed 1.6e4 <!-- claim: rate_feed_printed -->
   mol/(s·kg_cat) and the conversion 99.6 % <!-- claim: conversion_a+3_CO_U012 -->
   at U = 0.12 and 99.9 % <!-- claim: conversion_a+3_CO_U040 --> at 0.40.
   **Used as 8.8533 × 10⁻³**, which is what Krishna and Sie (2000, eq. 18) print; Yates
   and Satterfield's Table V gives 8.852e-3 <!-- claim: a_from_yates_table_v --> at
   220 °C. Of the four decades tried, only this one comes near both reported conversions.
2. **The rate basis.** Eq. 1 is labelled `-R_CO+H2`, and that is what Yates and
   Satterfield measured: moles of H₂ plus CO per mass of unreduced catalyst (1991,
   p. 168). Eqs. 19 and 20 put it into the CO balance with coefficient 1 and the H₂
   balance with 2, that is, as a CO rate, three times the measured activity. Krishna and
   Sie (2000, eq. 17) label the same law as a CO rate. Both are
   computed: 93.5 % <!-- claim: conversion_U012 --> and
   65.8 % <!-- claim: conversion_U040 --> with the authors' use,
   73.1 % <!-- claim: conversion_a-3_syngas_U012 --> and
   24.3 % <!-- claim: conversion_a-3_syngas_U040 --> with the rate as measured (at
   0.40 m/s outside the pressure range of the measurement).
   Over Figure 6 the rms deviation is 0.067 <!-- claim: fig6_rms --> and
   0.33 <!-- claim: fig6_rms_measured_rate -->: the authors' results are reproduced only
   with their own reading.
3. **The two diffusivities** are printed in the wrong order (p. 284 makes H₂ the slower
   molecule); Krishna and Sie (2000, p. 93) print CO 17.2 and H₂ 45.5 × 10⁻⁹ m²/s, and
   the page uses those. The printed order is a comparison case.

## The contraction, and which conversion eq. 21 means

Eq. 21 shrinks the large-bubble velocity with the syngas conversion χ. Read as the
molar conversion of the large-bubble gas, `(U − U_df)/(Uⁱ − U_df) = (1 + α)/(1 + α r)`
with `r` the syngas concentration relative to the feed; read as `χ = 1 − r`, it is
`1 + α(1 − r)`. The page uses the molar reading: 93.5 % <!-- claim: conversion_U012 -->
at U = 0.12 and 65.8 % <!-- claim: conversion_U040 --> at 0.40. The concentration
reading gives 93.2 % <!-- claim: conversion_concentration_reading_U012 --> and
63.7 % <!-- claim: conversion_concentration_reading_U040 -->, and evaluates eq. 21 at a
conversion that is 16.2 % <!-- claim: concentration_reading_chi_gap_U040 -->
(points of conversion) below the one that leaves the column. The paper's results do not
decide: on Figure 6's ε_s = 0.35 curve the molar reading is within
0.003 <!-- claim: fig6_absdev_max_eps_s_035 --> and the concentration reading misses by up to
0.023 <!-- claim: fig6_absdev_max_eps_s_035_concentration -->, but over all readings the
rms deviations are 0.067 <!-- claim: fig6_rms --> and
0.057 <!-- claim: fig6_rms_concentration -->.

## What is reproduced

- **Hydrodynamics: reproduced.** 5.9 % <!-- claim: holdup_mad_eps_s_0 -->,
  6.3 % <!-- claim: holdup_mad_eps_s_016 --> and 4.9 % <!-- claim: holdup_mad_eps_s_035 -->
  mean deviation at ε_s = 0, 0.16, 0.35 from 79 <!-- claim: n_used_total --> markers above 2 U_df, one set of
  constants. The coefficient was fitted by Krishna et al. (1997) to the same experiments
  and the exponents come from the gas-liquid fit of 1996; this page refits nothing. The agreement checks the transcription, not the correlation's
  predictive power.
- **Reactor conversions: reproduced, not validated.** The comparison is against
  the authors' simulation output; the paper compares with no reactor measurement. The
  text's 96 % at U = 0.12 is not what the paper's Figure 6 shows for 30 vol % solids
  (0.92 <!-- claim: fig6_reading_eps_s_030_U012 -->); it is what the figure shows for 35 vol %.
  Against that figure the model is within 0.003 <!-- claim: fig6_absdev_max_eps_s_035 --> on the
  ε_s = 0.35 curve and above the others: by 0.018 <!-- claim: fig6_dev_min_eps_s_030 --> to
  0.039 <!-- claim: fig6_dev_max_eps_s_030 --> at 0.30, by
  0.044 <!-- claim: fig6_dev_min_eps_s_025 --> to
  0.082 <!-- claim: fig6_dev_max_eps_s_025 --> at 0.25 and by
  0.089 <!-- claim: fig6_dev_min_eps_s_020 --> to 0.135 <!-- claim: fig6_dev_max_eps_s_020 --> at 0.20.
  The page does not identify what makes the misfit grow as the solids fraction falls. The
  dropped liquid outflow term is not it: it can only raise the conversion, by
  0.31 % <!-- claim: liquid_outflow_gain_ul01 --> (points) at 0.1 m/s of liquid.
- **Sensitivity: as the paper says.** A 3-fold kLa reduction changes the productivity by
  +1.2 % <!-- claim: kla_third_change -->, a 10-fold increase by
  -0.01 % <!-- claim: kla_tenfold_change -->, doubling a by
  56.9 % <!-- claim: a_double_change --> (paper 60 %).
- **Numerics.** The pymrm conversion converges at first order to an independent
  ODE route and is 2.9e-7 <!-- claim: pymrm_vs_ode_n1600 --> from it at 1600 cells.
  The syngas balance closes to round-off on every solve; it is an identity of the
  conservative scheme and cannot tell the two readings of eq. 21 apart.

## Three traps in the pymrm assembly

- Write the large-bubble balance for the molar flux, `q = s(state) y`, and convect
  `q` with a constant unit-velocity operator. The advective form `(U − U_df) dc/dz`
  drops `c d(U − U_df)/dz` and breaks the balance.
- The outlet needs `{"outflow": True}`, and the exit is read with
  `compute_boundary_values`. With no condition the outlet is closed to convection:
  at U = 0.12 `newton` still converges, to a conversion that looks plausible.
- Eq. 21 depends on the state, so the face velocity must be the upstream cell's;
  a cell-centred velocity array interpolated to the faces admits less than the
  feed at the inlet face.

## The diameter exponent of eq. 9

Eq. 9 is `ε_b = C · min(D_T, 1)^-0.18 · (U − U_df)^0.58`. At the reactor's 7 m the
cap makes the base 1, so the exponent is inert: deleting it leaves the conversion
unchanged. Figure 2 alone cannot separate `C` from the exponent: every marker is at
0.10 m, so it fixes only `C · D_T^n` = 0.454 <!-- claim: c_dt_product_0p10m -->. The
paper's Figure 3 can: it adds a 0.38 m column at ε_s = 0.35, where eq. 9 is within
2.1 % <!-- claim: holdup_mad_038m --> of the markers on average and the same `C · D_T^n`
with no exponent is 26 % <!-- claim: holdup_bias_038m_no_exponent --> too high. Between
0.38 m and the 1 m cap the exponent is an extrapolation. Eq. 9 at 0.10 m gives ε_b
1.514 <!-- claim: eps_b_ratio_0p10m_to_7m --> times the 7 m value and moves the U = 0.40
conversion to 60.6 % <!-- claim: conversion_U040_dt010 -->.

## Relationship to F1.4

Eq. 9 here has coefficient **0.3**; `F1.4`'s eq. 19 has **0.268**. The earlier
paper fitted gas–liquid systems, this one slurries above ε_s = 0.16. The page
tests both on the same markers: they are not interchangeable.

## Corrections

- 2026-11-03: stated the conversions as 93.1 % and 63.8 % (63.7 % in the text). The
  cell-centred velocity array was extrapolated to the inlet face, which admitted
  less large-bubble gas than the conversion counted as feed. With the face fixed and
  the same reading (χ = 1 − c/c_in) the model gives 93.2 % <!-- claim: conversion_concentration_reading_U012 -->
  and 63.7 % <!-- claim: conversion_concentration_reading_U040 -->. Separately, the
  page now reads χ as the molar conversion, giving 93.5 % <!-- claim: conversion_U012 -->
  and 65.8 % <!-- claim: conversion_U040 -->: a change of reading, not a fix. (The four
  numbers include the diffusivities corrected on 2026-12-22.)
- 2026-12-22: said the model's 90 % crossings are compatible with the paper's "below 0.3
  m/s" "but tighter, as it must be for a model that sits 3 points below the paper".
  Figure 6 crosses 90 % at 0.16 <!-- claim: fig6_u90_eps_s_030 --> m/s (30 vol %), before
  the model's 0.19 <!-- claim: u90_eps_s_030 -->: the model is looser there. The paper's
  "below 0.3 m/s" is the 90 % limit of no curve of the figure.
- 2026-12-22: said "No commercial FT slurry column data are public". That was not
  checked; what holds is that the paper compares with no reactor measurement.
- 2026-11-03: said "The likely candidate is the liquid outflow term" for the gap at
  low velocity. A liquid outflow of 0.1 m/s, as fast as the gas, adds
  0.31 % <!-- claim: liquid_outflow_gain_ul01 --> (points of conversion); 1 m/s adds
  1.6 % <!-- claim: liquid_outflow_gain_ul1 -->.
- 2026-11-03: said "The paper's own 96 % conversion at U = 0.12 m/s requires
  1.8 × 10⁻²" mol/(s·kg_cat). That matches no rate the page computes: the mean CO
  rate the 96 % needs is 5.4e-3 <!-- claim: rate_needed_U012 -->, the rate at the
  feed with the corrected prefactor is 1.6e-2 <!-- claim: rate_feed_corrected -->,
  and the model reaches 96 % only with the prefactor scaled by
  1.77 <!-- claim: rate_factor_for_96pct_U012 --> (the one root on the bracket 1 to 4).
  Also dropped: the unsourced statement that a commercial cobalt catalyst runs near
  1e-2.
- 2026-12-22: said "The ranking the paper draws, kinetics first, holds; "negligible"
  holds for the increase, not for the reduction", because a 3-fold kLa reduction changed
  the productivity by "-6.8 %", and in this list "the reactor is mostly, not fully,
  kinetically controlled". That came from the paper's two diffusivities, printed in the
  wrong order. With CO 17.2 and H₂ 45.5 × 10⁻⁹ m²/s the change is
  +1.2 % <!-- claim: kla_third_change -->: the reactor is kinetically controlled, as the
  paper states. The conversions stated as "93.3 % and 65.7 %" are
  93.5 % <!-- claim: conversion_U012 --> and 65.8 % <!-- claim: conversion_U040 -->.
- 2026-12-22: said "Eq. 1's rate is the CO rate, despite the subscript" and called the
  label a typo. The label is right: Yates and Satterfield measured moles of CO plus H₂.
  The authors' reactor equations use that rate as a CO rate, three times the measured
  activity; with the rate as measured the conversions are
  73.1 % <!-- claim: conversion_a-3_syngas_U012 --> and
  24.3 % <!-- claim: conversion_a-3_syngas_U040 -->.
- 2026-12-22: said "The 3-point gap at $U$ = 0.12 is not closed" and that the model sits
  below the paper at low velocity. The paper's Figure 6 reads
  0.92 <!-- claim: fig6_reading_eps_s_030_U012 --> there, not the 96 % of its text, and the
  model lies above it. The misfit that is not explained is the growth at lower solids
  fraction, up to 0.135 <!-- claim: fig6_dev_max_eps_s_020 --> in conversion.
- 2026-12-22: said of the exponent of eq. 9 that "nothing on this page tests it" and
  called the holdup comparison "validated against measurement". The paper's Figure 3
  has a second diameter, 0.38 m, where eq. 9 holds within
  2.1 % <!-- claim: holdup_mad_038m --> on average; and the coefficient 0.3 was fitted to
  these same experiments; the exponent was carried over from the gas-liquid fit of
  Krishna and Ellenberger (1996).
- 2026-11-03: the README and `meta.yaml` counted 99 digitised markers; the CSV has
  115 <!-- claim: data_rows --> rows, 95 <!-- claim: data_resolved --> resolved markers
  and 20 <!-- claim: data_cluster --> cluster detections.
- 2026-11-03: said "Leaving it `None` makes the pure-convection matrix singular, and
  the failure is silent" about a missing outlet condition. The pure-convection part is
  true; only the reactor case was wrong. In the reactor, with the exchange sink, the
  matrix is not singular; the outlet is closed to convection and the solve converges
  at U = 0.12 to a wrong conversion.
