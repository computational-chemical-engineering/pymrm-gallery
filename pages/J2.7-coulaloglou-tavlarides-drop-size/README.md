# J2.7: Coulaloglou and Tavlarides (1977), drop breakage and coalescence in a stirred vessel

C. A. Coulaloglou and L. L. Tavlarides, "Description of interaction processes in agitated
liquid-liquid dispersions", *Chem. Eng. Sci.* **32**, 1289-1297 (1977),
doi:10.1016/0009-2509(77)85023-9. The page rebuilds the paper's breakage, daughter,
collision and film-drainage kernels in a steady population balance for a continuous-flow
stirred vessel (fixed pivots, `pymrm.newton`), fixes what the paper does not print from its
own printed model numbers, and asks whether the scaling it derives for d_max from breakage
alone, N^(-6/5) where the exponential of eq. 14 dominates (p. 1291), holds for d32 in its
model, curves and data over 190 to 310 rpm; the paper does not name d32, but assumes this
exponent for the drops available for coalescence (p. 1292).

## Findings

- The paper prints no physical properties, and its time units disagree: the notation gives the
  frequencies in s^-1, p. 1294 and the Fig. 1 caption give theta = `10 min`. Fig. 1 fixes the
  reading. Eq. 36 at the caption constants fits the reads of g(v) in Fig. 1b with
  S = 45.11 <!-- claim: r4_fig1b_S --> cm3/s2 when the plotted numbers are the kernel's own values (free
  intercept 0.3 <!-- claim: r4_fig1b_icpt_t_kernel --> standard errors from zero, against 77.4 <!-- claim: r4_fig1b_icpt_t_x60 --> when they are
  read as 1/s shown per minute). With theta = `10` in the kernels' time unit the breakage-only
  density of Fig. 1a peaks at 81.9 <!-- claim: r4_fig1a_brk_peak_height --> mm^-3 at 0.0078 <!-- claim: r4_fig1a_brk_peak_v --> mm3, against the read
  83.5 <!-- claim: r4_fig1a_brk_peak_height_read --> at 0.0077 <!-- claim: r4_fig1a_brk_peak_v_read -->; with theta = `600` it peaks at 274.0 <!-- claim: r4_fig1a_brk_peak_height_readA -->.
- Counts are per vessel: counted per cm3 the calibrated omega_v is 0.0000906 <!-- claim: r3_pv_omega_v_ratio --> times
  the printed value. With S = 45.9898 <!-- claim: r3_S --> cm3/s2 calibrated to the printed calculated d32 of
  Fig. 2 and X = mu_c rho_c/sigma^2 from the printed efficiency "6 %", omega_v is
  1.0746 <!-- claim: r3_omega_v_ratio --> times the printed calculated value; the rounding of
  "6 %" moves the ratio from 1.0429 <!-- claim: r3_omega_v_band_lo --> to 1.1048 <!-- claim: r3_omega_v_band_hi -->, which excludes 1, and the feed from 1.0523 <!-- claim: r3_omega_v_ratio_feed_lo --> to
  1.0872 <!-- claim: r3_omega_v_ratio_feed_hi --> over feed mean diameters of `0.6 to 2 mm`. With theta = `600` it is
  1.0228 <!-- claim: r3_omega_v_ratio_readA -->, and its band includes 1: the one printed number that favours that reading.
- The exponent of d32 in N* over the paper's range is not -6/5 under either reading. The full
  model gives -1.157 <!-- claim: r5_m_full_0.05 -->, -1.110 <!-- claim: r5_m_full_0.10 --> and -1.084 <!-- claim: r5_m_full_0.15 --> (phi `0.05`, `0.10`, `0.15`;
  with theta = `600`: -1.075 <!-- claim: r5_m_full_0.05_readA --> to -1.020 <!-- claim: r5_m_full_0.15_readA -->); breakage alone with the
  residence time -1.405 <!-- claim: r5_m_brk_0.05 --> to -1.406 <!-- claim: r5_m_brk_0.15 -->; the closed form at d_max
  -1.368 <!-- claim: r2_slope_0.05 --> to -1.373 <!-- claim: r2_slope_0.15 -->, since y at d_max is 6.18 <!-- claim: r2_y_min --> to
  7.29 <!-- claim: r2_y_max --> and -6/5 is the limit y -> infinity. Even breakage alone misses -6/5 at the
  paper's y, and d32 is flatter still. At the finite y that g theta = 1 sets, the prefactor of
  eq. 14 steepens the exponent; coalescence flattens it by 0.249 <!-- claim: r5_shift_coal_0.05 --> to
  0.323 <!-- claim: r5_shift_coal_0.15 -->.
- The paper's own data are flatter than -6/5. At phi `0.05` the data slope is flatter than the feed
  band of the reconstruction by less than its standard error (-1.114 <!-- claim: r5_data_m_0.05 --> ± 0.0194 <!-- claim: r5_data_se_0.05 --> against -1.166 <!-- claim: r5_m_full_0.05_feed_lo --> to
  -1.131 <!-- claim: r5_m_full_0.05_feed_hi -->); at phi `0.10` and `0.15` they lie inside the feed band of
  the reconstruction (-1.092 <!-- claim: r5_data_m_0.10 --> against -1.120 <!-- claim: r5_m_full_0.10_feed_lo --> to
  -1.081 <!-- claim: r5_m_full_0.10_feed_hi -->; -1.059 <!-- claim: r5_data_m_0.15 --> against -1.095 <!-- claim: r5_m_full_0.15_feed_lo --> to
  -1.050 <!-- claim: r5_m_full_0.15_feed_hi -->). The paper's model lines give -1.114 <!-- claim: r5_line_m_0.05 --> to
  -1.074 <!-- claim: r5_line_m_0.10 -->. Pooled over the three holdups the slope is -1.0951 <!-- claim: r5_pooled_m --> ±
  0.0106 <!-- claim: r5_pooled_se -->, t = 9.9 <!-- claim: r5_pooled_t --> against -1.2, and 3 <!-- claim: r5_n_data_excl --> of the 3 holdups exclude
  -6/5 on their own at the two-sided `95 %` point of Student's t. Each data slope carries the
  larger of its regression error and the error that the figure reading passes on.
- The reconstruction lies within the reading error of the printed model lines of Fig. 3 at
  3 <!-- claim: r4_fig3_n_inside --> of 15 <!-- claim: r4_fig3_n_points --> conditions (largest deviation 0.0098 <!-- claim: r4_fig3_max_dev_mm --> mm; with
  theta = `600`, 1 <!-- claim: r4_fig3_n_inside_readA --> and 0.0241 <!-- claim: r4_fig3_max_dev_mm_readA --> mm). At the Fig. 2 point the printed
  line reads 0.2531 <!-- claim: r4_fig3_line_at_fig2_mm --> mm against the calibration target 0.250 <!-- claim: r3_d32_target_mm --> mm,
  2.6 <!-- claim: r4_fig3_line_minus_target_read_errors --> reading errors apart. Against the Fig. 4 lines the mean ratio is
  1.028 <!-- claim: r4_fig4_mean_ratio -->, the largest deviation 0.096 <!-- claim: r4_fig4_max_rel_dev -->. Its Fig. 2 density holds
  0.0275 <!-- claim: r4_fig2_frac_above_04_model --> of the volume above `0.4 mm` (theta = `600`: 0.00146 <!-- claim: r4_fig2_frac_above_04_model_readA -->)
  against 0.054 <!-- claim: r4_fig2_frac_04_0495_read --> between `0.4` and `0.495 mm` alone in the printed curve, a lower
  bound for its tail. The page names no cause.
- The paper's marching iteration with coalescence converges at the Fig. 2 point in
  253 <!-- claim: v4_march_sweeps --> sweeps to the Newton state. With the paper's stop rule
  (0.001 <!-- claim: v4_march_inc --> per increment, p. 1293) it stops after 32 <!-- claim: v4_march_stop_sweeps --> sweeps with d32
  lower than the steady state by a relative 0.00038 <!-- claim: v4_march_stop_gap -->. Newton from the breakage-only
  state converges at every condition of the page.

## Things to know before reusing this

- C1 to C4 were fitted to the drop size distributions and coalescence frequencies at phi `0.05`
  (p. 1294), and S here is calibrated
  to one printed model result: agreement with those figures is not a validation.
- theta = `10` in the kernels' time unit reproduces Fig. 1 and comes closer than theta = `600` to
  Figs. 2 and 3; only omega_v at the Fig. 2 point favours `600`. The steady state depends on
  g theta and h theta alone, so this is theta = `10 s`, or C1 and C3 sixty times smaller at
  theta = `10 min`; the paper does not say which. The unprinted feed moves S and the slopes (R3, R5).
- C3 carries the 12 l vessel volume (counts per vessel); scale-up to another vessel is not tested.
- Eq. 25 is used with the exponent 4 (eqs. 23, 24, 27), eq. 32 with its sign and variance
  corrected, and the daughter distribution normalised on [0, v'].
- The fixed pivot converges at second order (V3); the 15 conditions use q = 8 and 16 with one
  Richardson step.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the kernels (eqs. 36, 37), d_max, the paper's estimates, `SteadyPBE` (fixed-pivot steady balance with analytic Jacobian, solved by `pymrm.newton`) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/coulaloglou-1977-*.csv` | printed numbers, Fig. 1 reads, Figs. 3 and 4 symbols and model lines, the Fig. 2 theory curve, each with its provenance sidecar |
| `data/check_values.csv` | values of the page's functions at one test condition from a second route, asserted before any claim |

## Corrections

- 2026-11-29. The page said "Counts per vessel and frequencies in 1/s are the reading that
  reproduces the paper." and "The paper's own data lie between: flatter than -6/5, steeper than
  the reconstruction". Counts per vessel hold, but theta = `10 min` read as `600` s contradicts
  Fig. 1: the breakage-only density then peaks at 274.0 <!-- claim: r4_fig1a_brk_peak_height_readA --> mm^-3
  against the read 83.5 <!-- claim: r4_fig1a_brk_peak_height_read -->. With theta = `10` in the kernels' time unit it
  peaks at 81.9 <!-- claim: r4_fig1a_brk_peak_height -->, and at phi `0.10` the data slope -1.092 <!-- claim: r5_data_m_0.10 --> lies
  inside the feed band of the reconstruction, -1.120 <!-- claim: r5_m_full_0.10_feed_lo --> to -1.081 <!-- claim: r5_m_full_0.10_feed_hi -->.
- 2026-11-29. The page said "The paper's marching iteration with coalescence does not converge
  at the Fig. 2 point within its sweep limit." Its sweep left out the breakage self-term of each
  pivot; with it the iteration converges in 253 <!-- claim: v4_march_sweeps --> sweeps, and the paper's stop
  rule leaves d32 a relative 0.00038 <!-- claim: v4_march_stop_gap --> below the steady state.
