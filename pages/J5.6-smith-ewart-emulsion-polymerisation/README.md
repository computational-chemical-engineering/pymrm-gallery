# J5.6: Smith and Ewart (1948): the particle-number law of emulsion polymerisation and its constant

In Smith and Ewart's picture a soap micelle that catches a radical becomes a latex particle,
until the growing particles have taken up all the soap. The number of particles formed per
volume of water is `N = k (rho/mu)^(2/5) (a_s S)^(3/5)` with `0.37 < k < 0.53`, where `rho` is
the rate at which radicals form, `mu` the volume growth rate of a particle and `a_s S` the area
the soap can cover. **Both ends of that range and the exponents follow from the paper's
premises, one of which is that every particle grows from birth at the rate for half a radical.**
A new particle holds one radical and grows twice as fast: counting radicals from birth, for
instant termination and no escape of radicals, gives 0.3045 <!-- claim: r6_birth_k_lower --> to 0.400 <!-- claim: r6_birth_k_upper --> with the same `mu`. With
`mu` taken at one radical, as in Gardon (1971), that range is 0.402 <!-- claim: r6_birth_one_lower --> to 0.528 <!-- claim: r3_k_upper -->.

Source: W. V. Smith and R. H. Ewart, "Kinetics of emulsion polymerization", *J. Chem. Phys.* **16**,
592-599 (1948), doi:10.1063/1.1746951. The paper prints no physical values; the page works in the
paper's dimensionless groups. It also computes over what part of the paper's own (alpha, m) space
half a radical per particle holds, when the steady balance of eq. 1 is solved without its limiting
approximations.

## Findings

- Every printed Stage I constant follows from the premises, within 1.6244 <!-- claim: r34_hu_max -->
  half-units of its last printed digit; 3 <!-- claim: r34_n_round --> of the
  5 <!-- claim: r34_n_printed --> round correctly. The upper-bound constant is exactly
  `5^(3/5)/(3 (4 pi)^(1/5))` = 0.52774 <!-- claim: r3_k_upper --> (printed `0.53`), the lower one
  0.37040 <!-- claim: r4_k_lower --> (printed `0.370`). The constant of eq. 30 is
  1.1309 <!-- claim: r3_hu_c_y --> half-units from the printed `4.36` and that of t_1
  1.6244 <!-- claim: r4_hu_t1_const --> from the printed `0.650`: both equal the exact value cut, not rounded.
  The root y_1 = -2.1337 <!-- claim: r4_y1 --> holds as printed, but the five printed terms of eq. 29
  give a root of -2.1354 <!-- claim: r4_y1_n4 -->, 1.0851 <!-- claim: r4_hu_y1_n4 --> half-units off by rounding; cut, it is the printed value.
- The exponents `2/5` and `3/5` follow from the area law (a sphere growing at constant volume
  rate, `a ~ (t - tau)^(2/3)`) for both of the paper's capture rules, which then set only k. A rule
  that brings in the micelle size changes the exponents too: with capture proportional to radius
  and micelles of `0.15` times the radius of a particle grown for the time scale t* of the law (an illustrative
  value; the paper gives no micelle size), k is 0.4579 <!-- claim: r6_radius_k --> and the exponents are
  0.617 <!-- claim: r6_radius_exp_aS --> for `a_s S` and 0.383 <!-- claim: r6_radius_exp_rho --> for `rho`. When particles catch
  nearly all radicals and every micelle and particle counts alike, scaling gives `5/7` for `a_s S` and
  `2/7` for `rho`; a case near that limit gives 0.713 <!-- claim: r6_number_exp_aS --> and 0.287 <!-- claim: r6_number_exp_rho -->.
  The area bound ends Stage I 1.2332 <!-- claim: r4_ratio_t1 --> times later with
  0.70187 <!-- claim: r4_ratio_k --> times the particles.
- Stage I particles are not at the steady state of eq. 1. Under the paper's upper-bound rule no
  particle catches a second radical, so each grows at twice mu and k is multiplied by
  `2^(-2/5)`, with mu at half a radical. Under its
  area rule the particles still hold 0.566 <!-- claim: r6_birth_nbar_end --> radicals on average when the micelles run out. The same
  two-state balance with constant growth returns 0.3704 <!-- claim: r6_control_k -->, the paper's lower value. Gardon
  (*J. Polym. Sci. A-1* **9**, 2763-2773, 1971, doi:10.1002/pol.1971.150091002, only the abstract was read) treated
  this case before. His abstract reports no change in the final number of particles; the balance here gives
  8.5 % <!-- claim: r6_birth_excess --> more than growth at one radical throughout, cause not established.
- A population balance in particle volume, which does not use the paper's integral equation,
  reproduces both bounds: the extrapolated stage end is 1.3587 <!-- claim: r5_upper_t1_ext -->
  (upper) and
  1.6755 <!-- claim: r5_lower_t1_ext --> (lower)
  in units of t*, against the closed forms 1.3587 <!-- claim: r3_ts1_upper --> and
  1.6755 <!-- claim: r4_ts1_lower -->; the finest grid alone is off by its error estimates 0.000052 <!-- claim: r5_upper_t1_err_est --> and 0.000030 <!-- claim: r5_lower_t1_err_est -->.
- The paper reads `beta > 1` from eq. 10 (p. 595) and expects nbar near one half "if beta is
  sufficiently large". The exact solution of eq. 1 at `m = 0` puts that at beta of
  9.6723 <!-- claim: r1_beta_10pct_m0 --> for `10 %` and 99.667 <!-- claim: r1_beta_1pct_m0 --> for
  `1 %`; at `beta = 1` it is 0.88782 <!-- claim: r2_exact_nbar_beta1 -->. The series (14) is exact to
  second order (the next coefficient, 0.16667 <!-- claim: r2_exact_c3 --> (`1/6`), is not printed), and
  the Appendix construction is better: relative error
  -0.00089038 <!-- claim: r2_appendix_err_beta1 --> at `beta = 1`, against
  -0.061369 <!-- claim: r2_series_err_beta1 --> for the series.
- The Case 2 plateau needs small desorption: the smallest slope d ln nbar/d ln alpha reaches `0.1`
  only for m = k_0 a/k_t up to 0.0057763 <!-- claim: r1_m_plateau_01 -->, so by that threshold Case 2 is
  already gone above it (at `m = 0.3` the smallest slope is 0.45584 <!-- claim: r1_m03_min_slope -->).
  This slope is the response to the entry rate at fixed m. For a growing particle at fixed `rho'/N`,
  alpha ~ v and m ~ v^(2/3), and the smallest slope in v is at most `0.1` for m up to
  0.0178 <!-- claim: r1_size_m_plateau_01 -->.
  Any dip below `1/2` is gone from `m = 1/2` on: the closed form at `m = 1/2` has none, and none of
  the 8 <!-- claim: r1_scan_n_at_or_above_half --> scanned m at or above `1/2` (of
  25 <!-- claim: r1_scan_n_m --> up to `10`) has a slope minimum below `1/2` (minima found: 0 <!-- claim: r1_scan_n_min_at_or_above_half -->);
  there the slope falls from `1` to `1/2` with no plateau. This limit concerns the approach to Case 3
  (the dip lies at nbar = 0.75 <!-- claim: r1_m03_dip_nbar --> for `m = 0.3` and 1.41 <!-- claim: r1_m049_dip_nbar --> for `m = 0.49`); the paper's
  condition for Case 2, `k_0 a` "much smaller than `k_t`" (p. 596), is stricter. The boundary sits at `m = 1/2` because the large-alpha slope is
  `s = 1/2 + (2m - 1)/(4a) + O(a^-2)` with `a = sqrt(8 alpha)`; at `m = 0.3` and `alpha = 1e6` the
  page finds s - 1/2 = -3.5368e-5 <!-- claim: r1_asym_dev -->, within 0.00035 <!-- claim: r1_asym_gap -->
  (relative) of the asymptote.

## Things to know before reusing this

- Stage I particles are not at the steady state of eq. 1: each is born with one radical, so nbar is
  above `1/2` while particles form, also at large beta and small m.
- The law also needs a constant ratio of monomer to polymer in the particles, as the paper says (p. 597).
- The picture of particle formation in soap micelles is credited in the paper to Harkins (pp. 592 and 596).
- The closed form of eq. 1 in Bessel functions is later work, credited to Stockmayer (1957) and
  O'Toole (1965), neither of which was read for this page; it is not Smith and Ewart's.
- Nothing here says where a real system lies on the map, or that real particle numbers fall inside
  the bracket: the paper's bracket argument (p. 597) is heuristic and untested here.
- Eq. 8 is read with re-entry of desorbed radicals. The paper does not repeat this at eq. 8, but it
  speaks of "rapid exchange of free radicals between water phase and polymer particles" in Case 1
  (p. 594), and its balance needs it.
- Not covered: molecular weight, Case 1 water-phase kinetics (eqs. 3 to 6 and 9), experiments.

## Corrections

- 2026-12-23: stated of the exponents that "the capture rule sets only k". That holds for rules in which the micelles' share depends only on the covered fraction of the soap area, as in the paper's two; a rule with another length, such as capture proportional to radius, changes the exponents.
- 2026-12-23: Reuse named the values of beta and m as the check to make before the particle-number law is used. They concern the steady state of eq. 1; a Stage I particle is born with one radical, which lowers k also when both are met, with mu at half a radical.
- 2026-12-23: tied the paper's "without ever realizing case 2" to `k_0 a = k_t/2`. That boundary belongs to the approach to Case 3; the paper's own condition, `k_0 a` much smaller than `k_t`, is the one for Case 2.
- 2026-12-23: stated that `model.stage_closed(Stage(q=...))` "gives the bounds for another area law". It needs `find_roots`, and only its scaled values and the exponents of `rho` and `a_s S` hold for another law; the k values use the constant of a sphere with constant volume growth.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | closed form and truncated recursion of eq. 1, the Appendix I construction, exact series, the Stage I constants (Mittag-Leffler series), `StageIPBE` (population balance in particle volume, solved with `pymrm.newton`) and its variants `StageISizeCapture` and `StageIRadicals` |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/smith-ewart-1948-printed-numbers.csv` | the printed constants, exponents, coefficients and expressions, as strings, with their provenance sidecar |
| `data/check_values.csv` | values of the page's functions at test conditions from a second route, asserted before any claim |
