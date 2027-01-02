# J2.7: Coulaloglou and Tavlarides (1977), drop breakage and coalescence in a stirred vessel

Coulaloglou and Tavlarides (1977) put breakage and coalescence rates for drops in a stirred
vessel in one population balance. From the exponential term of the breakage rate they derive
that the maximum stable drop size falls with impeller speed as N^(-6/5) (p. 1291).
**Over the speeds and the three holdups of their Fig. 3 the Sauter mean diameter d32 falls
less steeply, with an exponent of -1.16 <!-- claim: r5_m_full_0.05 --> to -1.08 <!-- claim: r5_m_full_0.15 --> in the rebuilt model and -1.11 <!-- claim: r5_data_m_0.05 --> to -1.06 <!-- claim: r5_data_m_0.15 -->
in the data.** In the rebuilt model breakage alone gives -1.41 <!-- claim: r5_m_brk_0.15 -->, steeper than -6/5, and
coalescence flattens it. The paper prints no physical properties, so the page sets two property
groups from the paper's printed numbers and chooses the size of the feed drops.

C. A. Coulaloglou and L. L. Tavlarides, "Description of interaction processes in agitated
liquid-liquid dispersions", *Chem. Eng. Sci.* **32**, 1289-1297 (1977),
doi:10.1016/0009-2509(77)85023-9. The page rebuilds the paper's breakage, daughter,
collision and film-drainage kernels in a steady population balance for a continuous-flow
stirred vessel (fixed pivots, `pymrm.newton`) and compares the exponent of d32 in the model, in the
printed curves of Fig. 3 and in the data of Fig. 3. The paper does not state the -6/5 law for d32, but assumes this exponent
for the drops available for coalescence (p. 1292).

## Findings

- The paper prints no physical properties, and its time units disagree: the notation gives the
  frequencies in s^-1, p. 1294 and the Fig. 1 caption give theta = `10 min`, and the axis of
  Fig. 4 is in min^-1. The page reads them per minute, and Fig. 1 agrees. Eq. 36 at the caption constants fits the reads of g(v) in Fig. 1b with
  S = 45.11 <!-- claim: r4_fig1b_S --> cm3/s2 when the plotted numbers are the kernel's own values (free
  intercept 0.3 <!-- claim: r4_fig1b_icpt_t_kernel --> standard errors from zero, against 77.4 <!-- claim: r4_fig1b_icpt_t_x60 --> when they are
  read as 1/s shown per minute). With theta = `10 min` the breakage-only
  density of Fig. 1a peaks at 81.9 <!-- claim: r4_fig1a_brk_peak_height --> mm^-3 at 0.0078 <!-- claim: r4_fig1a_brk_peak_v --> mm3, against the read
  83.5 <!-- claim: r4_fig1a_brk_peak_height_read --> at 0.0077 <!-- claim: r4_fig1a_brk_peak_v_read -->; with theta = `600 s` and the constants per second it peaks at 274.0 <!-- claim: r4_fig1a_brk_peak_height_readA -->.
  The coalescence frequency of Fig. 1b is met at its smallest read volume but overestimated at
  larger ones, by up to a factor 1.66 <!-- claim: r4_fig1b_gamma_max_ratio -->; cause not established.
- Counts are per vessel, as p. 1290 defines them: counted per cm3 the calibrated omega_v is 0.0000906 <!-- claim: r3_pv_omega_v_ratio --> times
  the printed value. With S = 45.9898 <!-- claim: r3_S --> cm3/s2 calibrated to the printed calculated d32 of
  Fig. 2 and X = mu_c rho_c/sigma^2 from the printed efficiency "6 %", omega_v is
  1.0746 <!-- claim: r3_omega_v_ratio --> times the printed calculated value; the rounding of
  "6 %" moves the ratio from 1.0429 <!-- claim: r3_omega_v_band_lo --> to 1.1048 <!-- claim: r3_omega_v_band_hi -->, which excludes 1, and the feed from 1.0523 <!-- claim: r3_omega_v_ratio_feed_lo --> to
  1.0872 <!-- claim: r3_omega_v_ratio_feed_hi --> over feed mean diameters of `0.6 to 1.36 mm`. With theta = `600 s`
  the frequencies are in 1/s, and omega_v is 61.4 <!-- claim: r3_omega_v_per_min_ratio_readA --> times the printed value, which is per
  minute (Fig. 4).
- The exponent of d32 in N* over the paper's range is not -6/5 under either reading. The full
  model gives -1.157 <!-- claim: r5_m_full_0.05 -->, -1.110 <!-- claim: r5_m_full_0.10 --> and -1.084 <!-- claim: r5_m_full_0.15 --> (phi `0.05`, `0.10`, `0.15`;
  with theta = `600`: -1.075 <!-- claim: r5_m_full_0.05_readA --> to -1.020 <!-- claim: r5_m_full_0.15_readA -->); breakage alone with the
  residence time -1.405 <!-- claim: r5_m_brk_0.05 --> to -1.406 <!-- claim: r5_m_brk_0.15 -->; the closed form at d_max
  -1.368 <!-- claim: r2_slope_0.05 --> to -1.373 <!-- claim: r2_slope_0.15 -->, since y at d_max is 6.18 <!-- claim: r2_y_min --> to
  7.29 <!-- claim: r2_y_max --> and -6/5 is the limit y -> infinity. Even breakage alone misses -6/5 at
  the y that the page's S gives, and d32 is flatter still. At the finite y that g theta = 1 sets, the prefactor of
  eq. 14 steepens the exponent; coalescence flattens it by 0.249 <!-- claim: r5_shift_coal_0.05 --> to
  0.323 <!-- claim: r5_shift_coal_0.15 -->.
- The paper's data in Fig. 3 are flatter than -6/5. (Fig. 5 draws the points at phi `0.10` again, the
  two fastest about `0.02 mm` lower; a slope through its five points is steeper and does not exclude -6/5. The Fig. 2 caption agrees
  with Fig. 3.) At phi `0.05` the data slope is flatter than the feed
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
  to one printed model result: agreement with those figures is not a validation. The factor
  (1 + phi) was added after a first attempt did not fit the data over the entire holdup range (p. 1294), so the other
  holdups are not an independent test either.
- Give theta in minutes: theta = `10 min` meets g(v) and the breakage peak of Fig. 1 and comes closer than
  theta = `600 s` to Figs. 2 and 3. The frequencies are then in 1/min with N* in rev/s, as on the axis of
  Fig. 4; for a calculation in seconds divide C1 and C3 by 60 and give theta in s. The unprinted feed
  moves S and the slopes (R3, R5): a larger feed steepens the model's slope. The paper's model
  lines in Fig. 3, which need no choice of feed from the page, are flatter than -6/5 as well. Its model line in
  Fig. 5 is steeper, with an exponent of about `-1.4`.
- C3 belongs to the paper's 12 l vessel with its `10 cm` impeller. For a vessel of the same proportions
  and volume V in cm3 set `VT` to V, scale `D` with the cube root of V and use C3 x 12000/V. At the same
  theta, holdup and N*^3 D^2 (power per volume) d32 is then unchanged:
  0.2500 <!-- claim: reuse_24l_d32_mm --> mm at `24 l` for the Fig. 2 point. For other proportions the rule does not hold, and it is
  not a tested scale-up rule.
- Choose `octaves` so that the last pivot lies above the feed drops and also above the largest drops that
  coalescence forms: pairs whose volume passes the last pivot do not coalesce in the code. There is no
  warning, so repeat the run with a few more octaves; d32 must not change. Of a feed above the last pivot
  only the small end of its Gaussian enters, rescaled to the full flow (the feed of `2 mm` in the feed band
  enters for the larger part at `1.36 mm`).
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

- 2027-01-02. The page said that "The paper's printed model lines" are flatter than -6/5. That holds for the
  three lines of Fig. 3; the model line of Fig. 5 is steeper, with an exponent of about `-1.4`.
- 2027-01-02. The advice on `octaves` asked only for a last pivot above the feed drops. With small feed drops
  that is not enough: coalescence beyond the last pivot is left out without a warning, and d32 comes out too
  small. The page also listed `J2.2`, which is planned and has no page, and did not say that the constants come
  from one liquid pair.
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
- 2026-12-23. The page said of the time unit "the paper does not say which" and gave the model's
  frequencies in 1/s. The paper gives theta = `10 min` (p. 1294) and the axis of Fig. 4 in min^-1; only
  its notation list says seconds. The frequencies with the printed C1 and C3 are per minute.
- 2026-12-23. The page called omega_v under theta = `600` "the one printed number that favours" that
  reading. It compared a value per second with a printed value per minute; in one unit it is
  61.4 <!-- claim: r3_omega_v_per_min_ratio_readA --> times the printed value.
- 2026-12-23. The page said the paper prints no counting convention. Page 1290 defines N(t) as the total
  number of drops in the vessel; the printed omega_v of Fig. 2 confirms it.
- 2026-12-23. The page advised to divide C3 by the volume of another vessel. That switches coalescence
  off; the factor is `12000`/V, with V in cm3.
- 2026-12-23. The page gave its feed band as `0.6 to 2 mm`. The grid ends at `1.36 mm`, where the larger
  feed enters, so the band holds for `0.6 to 1.36 mm`.
- 2026-12-23. The page said "the paper does not name d32". The paper plots d32 in Figs. 3 and 5; what it does
  not do is state the -6/5 law for d32.
