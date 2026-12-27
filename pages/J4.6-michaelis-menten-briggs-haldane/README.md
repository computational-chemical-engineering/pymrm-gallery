# J4.6: Michaelis-Menten and Briggs-Haldane

**The Michaelis constant K_M of an enzyme does not tell you how fast the enzyme
binds and releases its substrate.** An enzyme binds a substrate reversibly (rate
constants k_1 for binding and k_-1 for release), and the complex then gives the
product (k_2). Froment, De Wilde and Bischoff derive the same rate law,
r = r_m C_A/(K_M + C_A) with C_A the substrate concentration, r_m the highest rate
and K_M the concentration at which half of it is reached, from two assumptions: with binding at equilibrium K_M is k_-1/k_1, with the complex at
steady state it is (k_-1 + k_2)/k_1. Rates measured at steady state give r_m and
K_M and cannot give the ratio k_2/k_-1, however many or precise they are. A batch
run started with substrate c_A0 and enzyme C_E0 does depend on the ratio, but at
the same r_m and K_M the ratio changes C_A by at most about
c_A0 C_E0/(c_A0 + K_M), and most in the first moments, while the complex forms.

## What it finds

**No steady-state rate measurement can separate the two readings of K_M, and this is exact.**
Substituting k_2 = r_m/C_E0, k_-1 = k_2/rho, k_1 = (k_-1 + k_2)/K_M into
eq. (1.5.1-13) returns eq. (1.5.1-15) identically and dr/drho = 0, in sympy. The
numerical sweep is a check on the code: with r_m and K_M fixed and rho = k_2/k_-1
swept over eight decades, the rate law from the elementary constants agrees with
eq. (1.5.1-15) to below 1e-14 <!-- claim: rate_law_rho_degeneracy_max_rel -->
relative on the nine swept rho, and to below 1e-14 <!-- claim: rate_law_rho_degeneracy_random_draws_max_rel -->
over 2000 random (rho, C_E0) draws. Raising k_2 by one percent with C_E0 left
alone moves it to 9.8e-3 <!-- claim: rate_law_break_k2_plus_1pct -->.

**A batch transient sees rho = k_2/k_-1, most while the complex forms.** With the
observables fixed, C_A(t) spreads by 0.9773 <!-- claim: rho_spread_induction_over_eps -->
eps cmol/L across those eight decades, eps = C_E0/(c_A0 + K_M), which is
0.9992 <!-- claim: rho_spread_induction_over_eps_cA0 --> eps c_A0. The time of that
maximum is proportional to the enzyme loading. At C_E0 = `1e-4 cmol/L` it is
2.011e-7 <!-- claim: rho_spread_induction_peak_min --> min, and half of the spread is left at
2.96e-4 <!-- claim: rho_spread_half_left_min --> min; at C_E0 = 8.59e-2 <!-- claim: CE0_discrimination_cmol_per_L -->
cmol/L it is 1.74e-4 <!-- claim: rho_spread_peak_min_at_discrimination --> min and
0.242 <!-- claim: rho_spread_half_left_min_at_discrimination --> min. A table sampled every 3 min
misses it at both loadings, and a uniform 181-point scan of the run reads the
maximum 66.3 % <!-- claim: sampled_max_shortfall_uniform_scan --> low. Froment's sentence that
"only transient experimentation (stopped flow, or relaxation ...) can help" when
the elementary constants are required points the same way.

**What a slow experiment needs.** For t >= 3 min (the table's first sample after
zero) 0.242 <!-- claim: rho_spread_over_eps_trace_limit --> eps cmol/L survives, or
0.248 <!-- claim: rho_spread_over_eps_cA0_trace_limit --> eps c_A0. Against the table's
`5e-4 cmol/L` print resolution that needs eps = 2.069e-3 <!-- claim: eps_star_rho_visible_at_print_resolution -->
with every other constant fixed, and eps = 5.798e-2 <!-- claim: eps_star_discrimination_with_compensation -->
with r_m, K_M and C_E0 free to compensate. The last number is for a true rho of
`1e4` fitted with `1e-4` and one sample per `0.75 min`; with the two exchanged it is
3.99e-2 <!-- claim: eps_star_comp_reversed -->. If C_E0 is known, eps = 7.0e-3 <!-- claim: eps_star_comp_CE0_known -->
is enough, and 7.0e-3 <!-- claim: eps_star_comp_CE0_known_reversed --> with the two exchanged.
These numbers are for c_A0 = `0.978 cmol/L`. Do not scale them to another c_A0. Repeat the computation
for yours: at c_A0 far below K_M a larger eps may not help.

**At the larger loading the rate law that starts at c_A0 no longer fits the free substrate.** On the
same 25 points, with r_m and K_M refitted, the integral of eq. (1.5.1-15) from c_A0 misses by
16.2 <!-- claim: refit_miss_free_rho_1e4 --> (rho = `1e4`) to 22.5 <!-- claim: refit_miss_free_rho_1em4 -->
(rho = `1e-4`) times the resolution, because the enzyme binds part of the substrate at once. With the
starting concentration refitted too, and the point at t = 0 left out, the largest miss is
0.58 <!-- claim: refit_start_free_miss_max --> times the resolution, but K_M is too high by
1.6 <!-- claim: refit_start_free_KM_low_pct --> % (rho = `1e4`) to 22 <!-- claim: refit_start_free_KM_high_pct --> %
(rho = `1e-4`). To get K_M there, fit the mass-action scheme. In
total substrate, C_A + C_A-E, with the start fixed at c_A0, the miss is 8.7 <!-- claim: refit_miss_total_rho_1e4 --> and
0.70 <!-- claim: refit_miss_total_rho_1em4 --> times. With nothing refitted, the largest
difference in time at rho = 1 is 88.9 <!-- claim: qssa_error_at_discrimination_eps_over_resolution -->
times the resolution in free and 38.8 <!-- claim: qssa_error_at_discrimination_eps_total_over_resolution -->
times in total substrate.

**How much of that is compensation.** The two epsilons are not the same
measurement: the first is a maximum over t in [3, 18] min of the rho-spread, the
second an RMS over a 25-point grid from t = 0 of a refitted misfit. The same RMS
on the same grid with nothing free gives eps = 3.185e-3 <!-- claim: eps_star_rms_25pt_grid_no_compensation -->.
Of the raw factor 28.0 <!-- claim: eps_star_raw_ratio_unlike_statistics -->,
1.539 <!-- claim: eps_star_statistic_and_window_factor --> is the change of
statistic and window and 18.20 <!-- claim: eps_star_compensation_penalty --> is
the price of compensation, which falls to 2.2 <!-- claim: eps_star_compensation_penalty_CE0_known -->
when C_E0 is known.

**On the actual data, rho is free.** Rawlings & Ekerdt's Exercise 9.15 gives
r_m = 0.162583 <!-- claim: mm_fit_rm_cmol_per_L_min --> cmol/(L min) and
K_M = 0.503055 <!-- claim: mm_fit_KM_cmol_per_L --> cmol/L at
4.02e-3 <!-- claim: mm_fit_rms_cmol_per_L --> cmol/L RMS, against
3.90e-2 <!-- claim: null_first_order_rms_cmol_per_L --> for the best
first-order null. Pinning rho anywhere in [1e-4, 1e4] and re-optimising the rest
moves the achievable sum of squares by 8.6 % <!-- claim: rho_profile_sse_span_fraction -->,
monotonically, and the two elementary-step parameters give
F = 1.27 <!-- claim: full_model_F_statistic --> against
F(2, 2) = 19.0 <!-- claim: full_model_F_crit_95 --> at 95 % (both models start from the
first point, so six points are free). The table is only
approximate for these models: in simulated runs of the two-parameter law F comes out
that large in about 7 % <!-- claim: full_model_F_simulated_share --> of the cases. So the
two parameters are not justified at the 5 % level, by a small margin.

## What it does not claim

It does not validate "the Michaelis-Menten mechanism". What the seven points
support is that a two-parameter law beats the best one-parameter simple order, by
9.71 <!-- claim: null_first_order_rms_ratio --> times in RMS. They do not show saturation:
the power law r = 0.118 <!-- claim: power_law_k --> C_A^0.60 <!-- claim: power_law_n -->, also with two
parameters and without a plateau, fits them to 4.95e-3 <!-- claim: power_law_rms_cmol_per_L -->
cmol/L RMS, 1.23 <!-- claim: power_law_rms_ratio --> times that of eq. (1.5.1-15).

## Two printed defects, reported and not repaired

Both are settled from the book's own equations and were read on 300 ppi crops.

- **p. 24**, verbatim: *"the rate levels off and becomes zero order with respect
  to the reactant, rA = k1CE0."* [sic] The limit of the book's own eq. (1.5.1-8)
  is k_2 C_E0; its eq. (1.5.1-15) calls k_2 C_E0 "the maximum possible rate"; its
  Problem 2.4(b) asks the student to show that limit; and k_1 C_E0 has units of
  1/s, which a rate cannot have.
- **p. 25**, verbatim: *"the Lineweaver-Burke plot of 1/r versus CA."* [sic] 1/r
  is exactly affine in 1/C_A (below 1e-13 <!-- claim: lineweaver_correct_axes_nonlinearity -->
  of its range off a straight line) and strictly convex in C_A. The statistic is
  a maximum, so the line that minimises it is the Chebyshev line: no straight
  line comes closer than 31.7 % <!-- claim: lineweaver_printed_axes_nonlinearity_minimax -->
  of the curve's range over 0.05 to 1.0 cmol/L, in closed form with three-point
  equioscillation. The best least-squares line is further out and depends on a
  convention: 50.3 % <!-- claim: lineweaver_printed_axes_nonlinearity --> under
  the page's logarithmic weighting, 66.9 % <!-- claim: lineweaver_printed_axes_nonlinearity_uniform_measure -->
  under a uniform one. Levenspiel p. 615 prints the reciprocal axes and no
  surname at all.

## Sources

**Read from:** Froment, G. F., De Wilde, J. & Bischoff, K. B., *Chemical Reactor
Analysis and Design*, 3rd edn, Wiley (2011), ISBN 978-0-470-56541-4, section
1.5.1, book pp. 23 to 26, eqs. (1.5.1-1) to (1.5.1-15).

**Origins, cited and not consulted:** Michaelis, L. & Menten, M. L., *Biochem.
Z.* 49, 333-369 (1913); Briggs, G. E. & Haldane, J. B. S., *Biochem. J.* 19,
338-339 (1925). Neither was read. Froment gives no reference for either name;
Levenspiel does (Problem 2.23, p. 37): he says that Michaelis and Menten (1913)
used an equilibrium assumption and that Briggs and Haldane used a steady-state
assumption in its place.

**The group eps:** Segel, L. A. & Slemrod, M., *SIAM Review* 31, 446-477 (1989),
read on pp. 450 (eq. 18b) and 451.

**Data:** Rawlings, J. B. & Ekerdt, J. G., *Chemical Reactor Analysis and Design
Fundamentals*, 2nd edn (2025 printing), Exercise 9.15: seven c_S-versus-time
pairs, provenance unstated by the source. The table is not an exactly-rounded
model evaluation (maximum residual 13.87 <!-- claim: mm_fit_maxres_over_print_resolution -->
times the print resolution), and K_M sits within 0.61 % <!-- claim: mm_fit_KM_rel_dev_from_half -->
of the round value 0.5 cmol/L. Nothing the page
concludes about the rate law depends on it.

**Levenspiel**, *Chemical Reaction Engineering*, 3rd edn (1999), p. 615, is used
for the reciprocal plot's axes and for his statement that fitting C_A versus tau
"is direct, is less prone to fiddling, and is more reliable"; his method is a
straight-line plot of the integrated law. On this one table the reciprocal plot, with
rates taken between neighbouring samples at their mean concentration and equal weights, returns
K_M -46.7 % <!-- claim: lb_KM_bias_vs_nls --> and r_m -34.1 % <!-- claim: lb_rm_bias_vs_nls -->
off the page's nonlinear fit of the integrated law; these rates alone
move K_M by 14.0 % <!-- claim: lb_KM_bias_finite_difference_only --> upward. With central differences at the
five inner samples the two are -26.4 % <!-- claim: lb_KM_bias_central_inner --> and
-15.7 % <!-- claim: lb_rm_bias_central_inner -->.

## Files

| file | what it is |
|---|---|
| `index.py` / `index.ipynb` | the page, paired by jupytext |
| `model.py` | the closed form, the scipy reference, `max_gap`, and the pymrm marchers `BatchMassAction` and `BatchReduced` |
| `test_model.py` | fast checks of `model.py` and one stored claim |
| `data/rawlings-ekerdt-ex9.15-batch.csv` | the seven printed points, with a sidecar that leads on the unstated provenance |
| `data/froment-1.5.1-printed.csv` | the first fifteen of the section's eighteen numbered equations and nine prose claims, verbatim, defects flagged and not repaired |
| `agreement.json` | the claims in format 2, the prose literals and the break table |

## Validation summary

- ten symbolic identities: seven re-derive numbered equations of (1.5.1-2) to
  (1.5.1-15), both routes, and three check stated properties;
- two conservation balances in the pymrm mass-action marcher, both below
  1e-13 <!-- claim: pymrm_substrate_balance_max --> cmol/L, on a model that
  integrates all four fields independently;
- backward Euler first order, the observed order farthest from 1 over successive
  differences 0.996 <!-- claim: pymrm_be_time_order -->, Richardson against Radau
  4.19e-7 <!-- claim: pymrm_richardson_vs_radau --> cmol/L, LSODA against Radau
  below 1e-9 <!-- claim: lsoda_vs_radau_reference --> cmol/L;
- two second routes: the fit through the pymrm marcher instead of the Lambert W
  closed form (k and K agree to below 1e-5 <!-- claim: fit_second_route_k_rel_diff -->
  and below 1e-6 <!-- claim: fit_second_route_K_rel_diff --> relative), and rho*
  from an analytic sensitivity with its maximum root-found, 2.1934e-3 <!-- claim: rho_star_equilibrium_analytic -->
  against 2.1951e-3 <!-- claim: rho_star_equilibrium_route -->,
  0.080 % <!-- claim: rho_star_equilibrium_two_route_rel_diff --> apart;
- a defect-injection table: every non-structural claim fails at least one row,
  and each row injects its defect through an argument of the study that
  computes the claim.

## Reuse

Fit eq. (1.5.1-15) directly and report (r_m, K_M). For a batch run with samples of the free
substrate fit its integral, with the starting concentration as a third constant and without the sample at t = 0, because the enzyme
binds part of the substrate at once. On nine exact runs at eps = `0.01` (c_A0 of `0.2` to 30 K_M,
rho of `0.01` to 100, 25 samples to 95 % conversion) a start fixed at c_A0 gave a K_M
5 <!-- claim: batch_fit_KM_start_fixed_low_pct --> to 47 <!-- claim: batch_fit_KM_start_fixed_high_pct --> %
too high, and a refitted start gave it within 8 <!-- claim: batch_fit_KM_start_free_worst_pct --> %. For samples
of the total substrate, free plus bound, the same fit with a refitted start works too. At a larger eps K_M
comes out too high also with a refitted start (see "What it finds"): fit the mass-action scheme there. The fit
of the seven-point table on this page keeps the start at the first point. The
product must not inhibit: with competitive inhibition by the product, with an inhibition constant
above K_M, the integral has the same form, so the fit is just as good and K_M is wrong. A run at
another c_A0 then gives another K_M.

Do not report k_-1/k_1 or (k_-1 + k_2)/k_1 as though the data
distinguished them. If you need them, use transient experimentation, or a batch run
at eps of order `0.1` with a known C_E0, and fit the mass-action scheme. Such a run gives k_2/k_-1
only when the two constants are not far apart and c_A0 is not small against K_M. For eps = `0.1`, c_A0 = `0.978 cmol/L` (twice K_M) and 25
samples of the free substrate, a ratio of `0.1` or 10 lies 2.19 <!-- claim: rho_limit_misfit_0p1_and_10_min --> times
the resolution of `5e-4 cmol/L` or more from the ends of the range, `1e-4` and `1e4`. A ratio of `0.01` or 100
lies 0.31 <!-- claim: rho_limit_misfit_0p01_and_100_max --> times the resolution or less from them: there you get only a bound.
Samples taken while the complex forms help when the ratio is small; at a ratio of 100 you still get only a
bound. You need them when C_E0 is not known. The complex forms with the time constant
1/[k_1(c_A0 + K_M)], at most C_E0 K_M/[r_m(c_A0 + K_M)]. If you linearise, the
abscissa is 1/C_A; and consider not linearising.

If you check the quasi-steady state, the group is eps = C_E0/(c_A0 + K_M), the
parameter of Segel and Slemrod. The largest error in the free substrate C_A(t) is at most about
eps c_A0: over 72 cases (rho `0.01` to 100, K_M `0.05` to `5` and c_A0 `0.05` to `20 cmol/L`,
eps `1e-3` and `0.1`) it was 0.013 <!-- claim: qssa_error_over_eps_cA0_min --> to
1.00 <!-- claim: qssa_error_over_eps_cA0_max --> times that. At rho = 1, comparing C_E0 with the
substrate alone mispredicts the error by a factor
95.0 <!-- claim: qssa_group_spread_CE0_over_cA0 --> over the K_M swept here, against
1.91 <!-- claim: qssa_group_spread_CE0_over_cA0_plus_KM --> for the group. At rho = 100 the group
is only an upper bound: the error per eps falls by a factor
32.9 <!-- claim: qssa_group_spread_CE0_over_cA0_plus_KM_rho100 --> over the same sweep.
The error in the product does not fall with it, so keep eps small.

To put this rate law in a pellet, give `Pellet.solve_nonlinear` of `B1.1` the rate
R(y) = y/(K_M/c_s + y), with c_s the surface concentration. That is minus
`BatchReduced(1, K_M/c_s).source(y)`, because that page wants a positive consumption
rate. Start from `y_init=np.zeros(n_r)` and check that no y is negative: beyond the
pole of R at y = -K_M/c_s there are other solutions. The eta it returns is relative
to r_m; divide by R(1) for the usual effectiveness factor. The
modulus is phi = R_p sqrt(r_m/(D_e c_s)), with R_p the pellet radius. The page on the immobilised
enzyme particle, `J4.7`, is planned and not built.

## Corrections

- 2026-12-27: said that at the larger loading "the rate law no longer fits the free substrate". That holds for the integral started at c_A0. With the start refitted it fits, and K_M is too high.
- 2026-12-27: the Reuse section advised to fit the integral of the rate law to a batch run without its conditions: a refitted start, the sample at t = 0 left out, no inhibition by the product. It also did not say that a batch run at eps of order `0.1` gives only a bound on k_2/k_-1 when the ratio is far from 1.
- 2026-12-27: called the rates of the reciprocal plot "central-difference rates". They are taken between neighbouring samples at their mean concentration. Central differences at the inner samples give other numbers.
- 2026-12-27: said that the gallery "is mostly tier-6". Most published pages have data of a better tier.
- 2026-12-23: stated "The maximum error in $C_{\rm A}(t)$ is $\approx 0.65$-$0.97\,\varepsilon$". The error is a concentration and the factor c_A0 was missing: it is at most about eps c_A0, and 0.013 <!-- claim: qssa_error_over_eps_cA0_min --> to 1.00 <!-- claim: qssa_error_over_eps_cA0_max --> times that in 72 cases. The spreads given as 0.9773 <!-- claim: rho_spread_induction_over_eps --> and 0.242 <!-- claim: rho_spread_over_eps_trace_limit --> eps are in cmol/L at c_A0 = `0.978 cmol/L`.
- 2026-12-23: stated that the group eps = C_E0/(c_A0 + K_M) is "derived here rather than taken from anywhere". It is the parameter of Segel and Slemrod (1989, eq. 18b); the page checks it by a sweep.
- 2026-12-23: stated that the 9.71 <!-- claim: null_first_order_rms_ratio --> times RMS ratio is "a claim about saturation". It compares two parameters with one; a two-parameter power law without a plateau misses the points by only 1.23 <!-- claim: power_law_rms_ratio --> times the RMS of eq. (1.5.1-15).
- 2026-12-23: stated "take `BatchReduced.source` to `J4.7` or `B1.1` unchanged". `J4.7` has no page, and `B1.1` wants a positive consumption rate, which is minus that source; unchanged, the pellet makes substrate.
- 2026-12-23: gave the time 2.011e-7 <!-- claim: rho_spread_induction_peak_min --> min of the largest spread without its enzyme loading, and called it "the number behind it" for Froment's sentence on stopped flow. The time is proportional to C_E0 and belongs to `1e-4 cmol/L`; at 8.59e-2 <!-- claim: CE0_discrimination_cmol_per_L --> cmol/L it is 1.74e-4 <!-- claim: rho_spread_peak_min_at_discrimination --> min. Froment's sentence gives no number.
- 2026-12-23: stated that over 2000 random draws the floating-point round trips are "inexact in most". They are inexact in about one draw in twenty-five.
- 2026-12-23: stated "A boundary null makes the true null distribution stochastically no larger, so 'not justified' holds a fortiori." The first half is right, the conclusion is not: a smaller null distribution makes a large F rarer. Simulated, F is that large in about 7 % <!-- claim: full_model_F_simulated_share --> of the runs, against 44 % from the table. The conclusion at the 5 % level stands, by a small margin.
- 2026-12-23: gave F = `1.90` against F(2, 3) = `9.55` for the two elementary-step parameters. Both models start from the first point, so six points are free, not seven: F = 1.27 <!-- claim: full_model_F_statistic --> against F(2, 2) = 19.0 <!-- claim: full_model_F_crit_95 -->.
- 2026-12-23: stated that the text layer of the book drops the leading term of eq. (1.5.1-17). The term is there; only the operators are stored as private characters.
