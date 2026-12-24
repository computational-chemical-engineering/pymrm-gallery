# H1.5: Tsotsis et al. (1992), packed-bed catalytic membrane reactor

T. T. Tsotsis, A. M. Champagnie, S. P. Vasileiadis, Z. D. Ziaka and R. G. Minet, "Packed bed
catalytic membrane reactors", *Chem. Eng. Sci.* **47**(9-11), 2903-2908 (1992),
doi:10.1016/0009-2509(92)87149-K.

Tsotsis et al. (1992) plot model curves for ethane dehydrogenation in a packed bed inside a
porous membrane tube, but print no rate constants or permeances. **Without the reaction in the
membrane wall and with the printed feed, their equations cannot give the curve of conversion
against residence time (Fig. 3b), whatever the permeance and rate constant: the model's highest
conversion is 10.07 <!-- claim: r4_max_sup_over_variants_pct --> %, the curve reaches
11.14 <!-- claim: r4_printed_10s_pct --> % at 10 s.** The wall passes every gas, so the limit is
the equilibrium of feed plus sweep at the shell pressure. The paper does not say whether its
pressures are absolute (used here) or gauge (limit 8.07 <!-- claim: r4_g_pk_ts_sup_pct --> %). The
equilibrium constant is from tables or the paper's tube-side line.

## Findings

The paper measured its kinetics and the permeability of all species involved in the reactions
(p. 2906) but prints neither, and its eq. 1 carries a reaction in the wall of a Pt-impregnated
tube; the page drops that term (A6) and leaves Pi and Da free.

- Fig. 3b is not reproduced by the printed model without its wall reaction. One bound holds for
  all eight closure variants (pressure read as gauge or absolute, tabulated or the paper's own
  equilibrium constant, reaction in the tube only or also in the shell; both scales proportional
  to residence time, the reaction at its fast limit): the model's highest supremum (the tube at
  drainage) is 10.07 <!-- claim: r4_max_sup_over_variants_pct --> %, 1.07 <!-- claim: r4_min_gap_10s_pt -->
  points short of the printed conversion at 10 s, 12.7 <!-- claim: r4_min_gap_10s_re --> times that
  node's reading error. The best variant (absolute pressures, tabulated equilibrium constant,
  reaction in the shell too) misses the printed model line by up to
  1.08 <!-- claim: r4_best_maxdev_pt --> points (at 10 <!-- claim: r4_best_maxdev_pt_node_s --> s,
  12.9 <!-- claim: r4_best_maxdev_pt_re --> of that node's reading errors) and by up to
  16 <!-- claim: r4_best_maxdev_re --> reading errors (at 9 <!-- claim: r4_best_maxdev_re_node_s --> s).
  On the gauge reading the best variant (the paper's own equilibrium constant, reaction in the shell
  too) misses by 3.07 <!-- claim: r4_g_pk_ts_maxdev_pt --> points; its supremum is
  8.07 <!-- claim: r4_g_pk_ts_sup_pct --> %.
- The model rises with falling slope in every variant: 0 <!-- claim: r4_n_convex_windows --> of
  1600 <!-- claim: r4_n_windows --> windows (second difference at the 2, 6 and 10 s nodes, 200
  values of Pi per variant) are convex. In the best variant the second difference over 2, 6 and
  10 s is -0.83 <!-- claim: r4_best_d2_wide_pt --> points, where the printed line is convex
  (0.81 <!-- claim: r4_printed_d2_wide_pt --> points,
  5.6 <!-- claim: r4_printed_d2_wide_sig --> reading errors). That conversion rises with Da, which
  makes the fast-reaction limit the envelope, was checked on the gauge tube-only variant
  (72 <!-- claim: r3_map_n_rise_with_Da --> of 72 <!-- claim: r3_map_n_pairs --> map pairs) and on the
  variants a_a7_ts, a_a7_t and g_pk_ts (135 <!-- claim: r4_var_n_rise_with_Da --> of
  135 <!-- claim: r4_var_n_pairs --> pairs).
- The cap is the equilibrium of feed plus sweep at the shell pressure, because the wall passes
  every gas. At the printed pressures the best variant reaches it when the tube is drained; with the
  tube at the shell pressure nothing drains (the tube outflow is 95.1 <!-- claim: cap_beta1_tube_flow_pct --> % of the
  feed) and the cap is the same, 10.07 <!-- claim: cap_beta1_X_pct --> %. The tube is drained (its outflow at the page's drainage threshold) at a permeation number of 2.82 <!-- claim: r3_Pi_d_DaT -->
  (gauge reading, tube-only reaction, test rate constant) and 1.91 <!-- claim: r4_best_Pi_d --> in
  the best variant (absolute reading, shell reaction, fast reaction). With the tube drained, its
  whole content reaches the shell and equilibrates there, so the supremum of the best variant,
  10.07 <!-- claim: r4_a_a7_ts_sup_pct --> %, is the sweep-diluted equilibrium at the shell pressure
  (the two differ by 0.00018 <!-- claim: r4_sup_minus_xeq_mix_pt --> points). That equilibrium
  reaches the printed conversion at 10 s only at a sweep ratio of
  1.36 <!-- claim: r4_Pr_needed_best -->, against the printed sweep ratio. The finite-volume solve (pymrm)
  confirms the best variant at its 6 s node: observed orders 1.01 <!-- claim: r4_fv_best_order_min -->
  to 1.02 <!-- claim: r4_fv_best_order_max -->, extrapolated conversion
  9.3475 <!-- claim: r4_fv_best_extrap_pct --> %, its gap to the Radau value
  0.008 <!-- claim: r4_fv_best_gap_over_err --> times its extrapolation-error estimate; the test and the suprema themselves run
  on the local-equilibrium integration and Radau.
- The equilibrium lines favour the gauge reading; the page carries both. On the dilute lines of
  Fig. 2a the rms deviation is 0.65 <!-- claim: r1_rms_2a_gauge --> points against
  5.66 <!-- claim: r1_rms_2a_abs --> on the absolute reading; pooled, the dense lines do not separate
  the readings (rms 1.19 <!-- claim: r1_rms_dense_gauge --> against 1.41 <!-- claim: r1_rms_dense_abs -->): the
  tube-side lines fit better on the absolute reading (0.44 <!-- claim: r1_rms_dense_tube_abs --> against
  1.10 <!-- claim: r1_rms_dense_tube_gauge -->), the shell-side lines on the gauge reading
  (1.27 <!-- claim: r1_rms_dense_shell_gauge --> against 1.87 <!-- claim: r1_rms_dense_shell_abs -->). The model curves do not favour
  the gauge reading: with the tabulated equilibrium constant, 51 <!-- claim: r1_n_model_above_cap_gauge --> of their
  54 <!-- claim: r1_n_model_lines --> readings lie above the highest conversion the model can give on the gauge
  reading, 3 <!-- claim: r1_n_model_above_cap_abs --> on the absolute one.
  On the gauge reading the dense-feed lines lie above what the printed dense feed gives (mean residual, computed minus
  read, -1.14 <!-- claim: r1_mean_dense_gauge --> points); an H2 fraction of
  4.47 <!-- claim: r1_fit_yH_pct --> % in place of the printed one, or K_p times
  1.37 <!-- claim: r1_fit_Kmult -->, lowers the dense rms from 1.19 <!-- claim: r1_rms_dense_gauge -->
  to 0.28 <!-- claim: r1_fit_yH_rms --> or 0.35 <!-- claim: r1_fit_Kmult_rms --> points; both are
  fits on the gauge reading, not the authors' inputs, and the bound of 10.07 <!-- claim: r4_max_sup_over_variants_pct --> % does not use them: with them
  the limit on the gauge reading would be 7.73 <!-- claim: r1_cap_fit_yH_gauge_pct --> or 7.93 <!-- claim: r1_cap_fit_Kmult_gauge_pct --> %.
  The same two fits made on the absolute reading give an H2 fraction of
  12.79 <!-- claim: r1_fit_yH_abs_pct --> % or K_p times 0.749 <!-- claim: r1_fit_Kmult_abs -->, and lower the limit there to
  8.64 <!-- claim: r1_cap_fit_yH_abs_pct --> or 8.35 <!-- claim: r1_cap_fit_Kmult_abs_pct --> %. Neither fit lifts the limit to the 11.14 <!-- claim: r4_printed_10s_pct --> % of the curve. Two printed copies of one shell-side line disagree by
  0.61 <!-- claim: r1_m3_gap_pt --> points.
- On the gauge reading all 29 <!-- claim: r2_n_symbols --> digitised measured points lie above the
  shell-side equilibrium computed for the printed feeds by more than two reading errors
  (29 <!-- claim: r2_n_above_shell -->), 29 <!-- claim: r2_n_above_tube --> above the tube-side one, and
  27 <!-- claim: r2_n_above_mix --> above the sweep-diluted equilibrium, the highest
  conversion the page's model reaches with the tabulated equilibrium constant, for any permeation number and rate constant; with the constant of the paper's own tube-side line
  11 <!-- claim: r2_n_above_ceiling_pk --> points lie above it (3 <!-- claim: r2_n_above_ceiling_pk_abs --> on the absolute reading); the smallest margin among the 27 is
  0.0015 <!-- claim: r2_mix_min_margin_pt --> points from its two-reading-error threshold. On the
  absolute reading the counts are 25 <!-- claim: r2_n_above_shell_abs -->,
  29 <!-- claim: r2_n_above_tube_abs --> and 2 <!-- claim: r2_n_above_mix_abs -->. Against the lines
  as drawn in the paper, 28 <!-- claim: r2_n_above_shell_drawn --> of the points lie above the shell-side equilibrium:
  the first point of Fig. 3a (5.11 <!-- claim: r2_drawn_low_point_pct --> %) lies below it
  (5.40 <!-- claim: r2_drawn_low_line_pct --> %).

## Things to know before reusing this

- The paper defines neither conversion, sweep ratio, residence time nor its two equilibrium lines;
  each reading is a named assumption on the page, and the missing ingredient
  may be in the papers the source names for its permeabilities and for the kinetics in the catalytic membrane reactor without a packed bed (Champagnie et al., 1990, Chem. Eng. Sci. 45,
  1443, and 1992, J. Catal.) or in the thesis (Champagnie, 1991); it says that the kinetics of the packed-bed reactor are beyond its scope. None was read for this page. The page does not say the paper's curves are wrong.
- No rate constant, permeance or porosity on the page is the paper's; of the layer the paper prints
  the pore diameter and the fitted thickness, used in R5 only; the page
  predicts no physical reactor.
- Not covered: the energy balances, the pressure drop (the paper adds Ergun-type equations, p. 2905;
  A8 neglects it), reaction inside the membrane, any steam reforming model; the Fig. 4 measured
  points are not digitised.

## Corrections

- 2026-12-23: the page stated that the cap on conversion is drainage of the tube. The cap is the
  equilibrium of feed plus sweep at the shell pressure; it is the same when nothing drains.
- 2026-12-23: the sweep-diluted equilibrium was called the reference a membrane must beat. It is the
  highest conversion the page's model can give with the tabulated equilibrium constant; measured
  points above it are out of the model's reach.
- 2026-12-23: the page stated that the initial-value route closes the atom balances only to its
  tolerance. At the tolerance used it closes them to round-off, as the finite-volume route does.
- 2026-12-23: the page multiplied the permeation number by the bed voidage. If the residence time is
  that in the gas volume of the bed, the permeation number is divided by the voidage.
- 2026-12-23: the reuse advice gave `LocalEquilibrium` without `eps`. With a wall that can empty the
  tube the integration then does not finish; `eps=0.01` is needed.
- 2026-12-23: the reuse advice gave `source` for the wall of page `H1.4`. Its flux is linear in partial
  pressure; the palladium wall of `H1.4` follows a square-root law.
- 2026-12-23: the page stated that the figures favour the gauge reading. The equilibrium lines do, the
  model curves do not.
- 2026-12-23: the page stated that no layer property on it is the paper's. The pore diameter and the
  fitted thickness are.
- 2026-12-23: the page pointed to the thesis only for the missing ingredient. The paper first names
  published papers for the permeabilities and for the kinetics without the packed bed.
- 2026-12-23: the page took the shell-reaction variant to bracket the wall reaction, without showing it. The
  bound is for the model without its wall reaction.
