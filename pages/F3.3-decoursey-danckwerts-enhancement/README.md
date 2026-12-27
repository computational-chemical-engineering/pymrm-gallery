# F3.3: DeCoursey (1974), an explicit enhancement factor for the Danckwerts model

W. J. DeCoursey, "Absorption with chemical reaction: development of a new relation for the
Danckwerts model", *Chem. Eng. Sci.* **29**, 1867-1872 (1974),
doi:10.1016/0009-2509(74)85003-7.

A gas that dissolves in a liquid and reacts there irreversibly with a dissolved reactant B (first order
in each) is absorbed faster than without the reaction; the ratio of the two rates is the enhancement
factor. DeCoursey (1974) derived an explicit but approximate formula for it, his Eq. (21), for
Danckwerts' surface-renewal model, in which liquid at the surface is replaced by fresh liquid at random
moments. He expected it to be within about 12 per cent of the exact result of that model at all
practical values of the parameters, but knew of no numerical solution to test it on (p. 1870). This page
computes the exact result. **For the 12 combinations of his Table 2 (enhancement by an instantaneous
reaction between 3 and 21, diffusivity of B `0.02`, 1 or 10 times that of the gas) the formula is never
more than 6.3 % from the exact model, for a dimensionless reaction rate $M$ from `0.01` (very slow) to
100 000 (nearly instantaneous).**

- **Structure:** `S4` (1-D transient PDE; the catalogue line says `S3`), tier T1, data tier 6
  (nothing measured).

## Findings

- **On the paper's grid the prediction holds, with room to spare.** Over the 12 cases of Table 2 the worst error
  of Eq. (21) against the exact Danckwerts model is 6.2705 <!-- claim: r1_worst_abs_pct --> %
  in magnitude (at E_a = 11, D_B/D_A = `0.02`, M = 46.78 <!-- claim: r1_worst_M -->), so
  12 <!-- claim: r1_n_within --> of 12 cases are within the paper's "about 12 per cent", a margin of
  1.9137 <!-- claim: r1_margin --> (the bound divided by the worst error). At D_B/D_A of 1 and 10 the worst error is
  3.2053 <!-- claim: r1_max_r_ge1_pct --> %. Every worst point of the 12 cases is root-found inside the
  window and Richardson-extrapolated (largest error estimate
  0.0039 <!-- claim: r1_max_errest --> points).
- **F3.1's film figure is the model difference.** At F3.1's worst point Eq. (21) is
  8.7301 <!-- claim: f31_decoursey_worst_error_pct_loaded --> % above the film model (loaded
  from F3.1) and -0.0012 <!-- claim: r2_at_f31_M_pct --> % from the Danckwerts model (size 0.0012 <!-- claim: r2_at_f31_M_abs --> %, within 0.01 %).
  Against its own model the worst at E_a = 100, D_B/D_A = 1 is
  2.855 <!-- claim: r2_ea100_worst_pct --> % (Richardson estimate 0.0060 <!-- claim: r2_ea100_errest --> points) at M =
  4.72e4 <!-- claim: r2_ea100_worst_M -->, 0.327 <!-- claim: r2_share_of_f31 --> of F3.1's
  worst, at a different M.
- **At large M the bridging relation offsets most of the error.** At equal diffusivities the bridging relation (15) is
  exact for the Danckwerts model (extrapolated gap at most 1e-6 <!-- claim: r2_idgap_ext -->), so the error of
  Eq. (21) comes from replacing B in the reaction term by the time mean of its interfacial value. With the
  exact mean that replacement (Eq. 19) overestimates E by up to 29.988 <!-- claim: r3_e19_max_pct --> % on the
  window, still rising at its end; Eq. (21) stays within 2.4208 <!-- claim: r3_e21_max_r1_pct --> %, because (15)
  then gives a lower mean. The replacement drops the change of B with time and with depth; the page does not
  separate the two.
- **Table 1 recomputed** with the exact Higbie average: 2 <!-- claim: r4_n_round --> of 7
  printed corrections round from the recomputed value, 7 <!-- claim: r4_n_allow --> of 7 are
  within the accuracy Brian et al. state for their charts plus half a unit; the largest gap is
  1.6888 <!-- claim: r4_max_gap --> points, at M = 24 (printed 6, recomputed
  4.3112 <!-- claim: r4_corr_4 -->). **Table 2**: 24 <!-- claim: r5_n_inside --> of 24
  printed range ends are within that allowance, and the exact maxima are
  4.8421 <!-- claim: r5_max_equal_pct --> % (equal diffusivities) and
  12.907 <!-- claim: r5_max_002_pct --> % (D_B/D_A = `0.02`), under the paper's "no more than 6"
  and "no more than 14". The comparisons with Tables 1 and 2 are weak tests: the
  allowance, about `3.5` points, is as large as most of the printed corrections.
- **The premise** that the two models "agree within 3 per cent" (p. 1870) holds: the Higbie
  pseudo-first-order form differs from the Danckwerts one by -2.5494 <!-- claim: r6_pfo_worst_pct --> % at worst (M =
  1.2659 <!-- claim: r6_pfo_worst_M -->).
- **Misprint:** Eq. (23) prints erfc where erf is meant: the paper calls it the Higbie
  pseudo-first-order expression with M replaced (p. 1869), and with erfc that form tends to
  infinity as M goes to 0 instead of to 1.

## Things to know before reusing this

- Eq. (21) is a Danckwerts-model estimate. For the Higbie model the paper finds it as good as Hikita and
  Asai's Eq. (23) (p. 1870); the recomputed corrections reach 4.8421 <!-- claim: r5_max_equal_pct --> % at equal
  diffusivities and 12.907 <!-- claim: r5_max_002_pct --> % at D_B/D_A = `0.02`. It is not a film-model estimate
  (F3.1).
- At unequal diffusivities E_a and q = B0/(z A_i) are linked by the exact penetration relation
  (`q_from_ea`, `ea_from_q`), not by Eq. (14), which the paper says is exact only for equal diffusivities. At
  large M Eq. (21) tends to E_a, so an error in E_a passes in full to E.
- When E_a is not small against sqrt(M) the default grid of `RenewalMarch` can be too coarse, without a warning: at D_B/D_A = 10,
  M = `1.6e5` and B frozen, E_D is off by -8.1879 <!-- claim: v6_default_err_pct --> %. The Reuse section gives a rule
  for the first cell; with it the error is -0.75160 <!-- claim: v6_rule_err_pct --> %.
- At the test case (E_a = 6, D_B/D_A = 1) the fast-reaction approach falls nearly as 1/M: d ln(E_a - E_D)/d ln M is
  -0.99164 <!-- claim: v1_fast_slope --> between M = `1e4` and `1e5`; at unequal diffusivities it was not measured.
- Not covered: reversible reactions, A_0 not zero, other orders, experiments.

## Corrections

- 2026-12-23: stated that "treating B_i/B_0 as though it were constant with time" alone overestimates E by up to
  29.988 <!-- claim: r3_e19_max_pct --> %. That figure is for Eq. (19) with the exact mean, which drops the change of
  B with time and also with depth; the page does not separate the two.
- 2026-12-23: stated, citing Tables 1 and 2, that Eq. (21) is not a Higbie estimate. The paper concludes from those
  tables that it approximates the Higbie numbers as well as Hikita and Asai's Eq. (23) does (p. 1870).
- 2026-12-23: stated that for A_0 not zero only the source and the boundary values change, not the averages. The
  paper's E is based on A_i - A_0 and the class on A_i, so the averages of the class must be divided by 1 - A_0/A_i.
- 2026-12-23: named a page `F3.4` on Danckwerts' theory, which does not exist; that page is `A3.3`.
- 2026-12-23: stated without its condition that E_a - E_D falls as 1/M in the fast limit. It was measured at E_a = 6,
  D_B/D_A = 1 only.
- 2026-12-27: said that `RenewalMarch` returns its averages "at every $M$ below the march's end over 30", without the
  condition that the grid must resolve the reaction layer when E_a is not small against sqrt(M).
- 2026-12-27: the Reuse section recommended Eq. (21) without saying that at unequal diffusivities its E_a must come from the penetration
  relation.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | Eqs. (20) to (23), the pseudo-first-order forms, the penetration relation for q, `RenewalMarch` (the exact model, pymrm finite volumes and newton per BDF2 step) and `History` (Danckwerts and Higbie averages and their derivatives) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/decoursey-1974-printed-numbers.csv` | Tables 1 and 2 and the stated accuracies, as printed strings, with their provenance sidecar |
| `data/check_values.csv` | values of the page's functions at the test condition from a second route, asserted before any claim |
