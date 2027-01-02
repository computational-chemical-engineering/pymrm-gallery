# D2.2: Parametric sensitivity and runaway in a fixed bed

**In a cooled tubular reactor with an exothermic first-order reaction, a small rise of
the inlet pressure can turn a mild hot spot into a runaway, and two criteria from 1970
estimate the critical inlet pressure without integrating the reactor: the first from
the highest point of the curve on which all temperature maxima lie in the
pressure-temperature plane, the second from the first inflexion point of the
temperature profile before its maximum. For the paper's base case, with feed and wall
at the same temperature between 600 and 700 K, each criterion gives a lower and an
upper limit that lie far apart, by 27 <!-- claim: bracket_width_c1_min_pct --> to
66 <!-- claim: bracket_width_c1_max_pct --> % of the critical pressure for the first and
21 <!-- claim: bracket_width_c2_min_pct --> to 37 <!-- claim: bracket_width_c2_max_pct --> %
for the second, but the mean of the two is only
0.3 <!-- claim: mean_error_c1_min_pct --> to 1.2 <!-- claim: mean_error_c1_max_pct --> % (first) and
1.7 <!-- claim: mean_error_c2_min_pct --> to 4.7 <!-- claim: mean_error_c2_max_pct --> % (second)
above that criterion's own value from integration. The second criterion is the more
conservative one only in the simplified form the paper uses: with the full locus of
inflexion points its critical pressure is
4.9 <!-- claim: inflexion_above_c1_min_pct --> to 20.5 <!-- claim: inflexion_above_c1_max_pct --> %
above that of the first. At 625 K the first criterion marks the start of the sensitive
region: about 10 <!-- claim: steepest_sensitivity_above_crit_pct --> % above its critical
pressure, 1 % more inlet pressure raises the hot spot by
304 <!-- claim: dT_hotspot_1pct_converged_K --> K. The climb weakens as the wall gets
hotter: at 650 K the same 1 % gives about 28 <!-- claim: dT_hotspot_1pct_650K_max_K --> K
at most, and at 700 K less than 5 K, up to twice the critical pressure.**

- **Structures:** `S2` (plug flow with reaction)
- **Reference:** Van Welsenaere & Froment (1970), Chem Eng Sci 25(10) 1503–1516,
  doi:10.1016/0009-2509(70)85073-4
- **Runtime:** about 25 s
- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`
  (`VWFCase`, the criteria `t_max_peak`, `t_tangency`, `inlet_limits`, the
  phase-plane `back_integrate`, `critical_p0_inflexion` for the full inflexion locus,
  the pymrm reactor `RunawayTube` with
  `trace_inlet` for continuation, and `critical_p0`), tested by `test_model.py`

## Agreement

**0.054 <!-- claim: examples_mean_dev_pct --> % mean absolute deviation for
30 <!-- claim: n_examples --> of the numbers printed in their Section 6**, worst
0.40 <!-- claim: examples_worst_dev_pct --> %, nothing fitted. Split by what they
test: 0.051 <!-- claim: criterion_mean_dev_pct --> % over the 25 closed-form
criterion values, 0.069 <!-- claim: integration_mean_dev_pct --> % over the 5
numerical-integration values.

Separately, the pymrm reactor solve and an independent phase-plane
back-integration agree on the critical inlet pressure to
**0.18 <!-- claim: cross_method_worst_pct --> %** over 600–700 K, the first-order
upwind error at 1500 cells. Those two numbers are the only pair on the page that
does not involve the paper.

## Provenance: tier 6, not experimental

The paper contains **no experimental data of any kind.** Every value here is the
authors' own computed result: partly closed-form extrapolation, partly their
Runge–Kutta integration. The page is validated against a published reference
solution in the same sense as `B1.1` and `F3.1`. Do not describe it as validated
against experiment.

## Two traps

1. **`c_p` is printed as kcal/m³·°C: it is already volumetric.** Multiplying by
   `rho_g` "to fix the units" changes `B` and `C` by that factor and moves the
   runaway boundary with no other symptom. `rho_g` appears only in `A`. The
   break table runs this trap first.
2. **The Elsevier full-text API is useless for the numbers in this paper.** It
   returns the publisher's OCR of the 1970 scan, which discards the mid-dot
   decimal separator: `R = 00125 m` for 0.0125 m, `b = 19837` for 19.837,
   `001353` for 0.01353 atm. Excellent for prose, unusable for parameters.
   Everything numeric here was read from a 600 dpi page render.

The check of the reading costs nothing and is in the notebook: it recomputes
quantities that the paper prints and that were not used to obtain the table. Together
they test every constant except the velocity `u`: t_w and T_M depend on `a`, ln K on `b`
and the groups A and C, and the Example 1 bracket on all constants but `u`. The velocity
only converts the contact time into a length.

## What the page adds

Their Figs. 6 and 7 are graphical solutions of one implicit equation (Eq. 20),
included explicitly so no computer was needed. Solving it directly turns both
into checks. Their Fig. 8, recomputed by the same back-integration at 21 wall
temperatures, puts percentages on what the figure draws as curves: the second
criterion (in the paper's simplified form) has the narrower bracket and the more
conservative critical value, as the paper states, but the **first** criterion's
midpoint is the better estimate at every wall temperature. The paper prints numbers
for both only at 625 K (its Fig. 8 has the curves from 600 to 700 K), where the
midpoints are already
0.8 <!-- claim: mean_error_c1_625K_pct --> % and
3.2 <!-- claim: mean_error_c2_625K_pct --> % above their exact values.

The second criterion rests on a simplified locus of the inflexion points (Eq. 18). With
the full locus the first inflexion before the maximum appears at
0.01805 <!-- claim: p0_inflexion_at_625K --> atm at 625 K,
9 <!-- claim: inflexion_above_c1_625K_pct --> % above the first criterion's critical pressure,
so the simplification is what makes the second criterion the more conservative one.

The pymrm reactor confirms the criterion-1 values, and `pymrm.continuation`
draws the hot spot through the runaway region: at 625 K, 1 % more inlet pressure
from 0.0182 atm raises it by 304 <!-- claim: dT_hotspot_1pct_converged_K --> K
(converged in the grid). At 625 K the steepest relative sensitivity lies about
10 <!-- claim: steepest_sensitivity_above_crit_pct --> % above criterion 1's critical
inlet pressure: there the criterion marks the start of the sensitive region, not the
cliff. At 700 K there is no cliff up to twice the critical pressure: 1 % more inlet
pressure raises the hot spot by less than 5 K (largest rise
4.6 <!-- claim: dT_hotspot_1pct_700K_max_K --> K). On the default 1500 cells the steep part is under-resolved by a few kelvin
(3.1 <!-- claim: hotspot_grid_err_0182_K --> K at 0.0182 atm).

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/D2.2-van-welsenaere-froment-runaway/index.py   # after editing index.py
python scripts/run_kernels.py pages/D2.2-van-welsenaere-froment-runaway
GALLERY_OFFLINE=1 python -m pytest -q pages/D2.2-van-welsenaere-froment-runaway/test_model.py
```

No PDF is needed to rebuild: both datasets are committed CSVs.

## Corrections

- 2026-10-30: stated that past the critical inlet pressure the reactor has no
  bounded hot spot and that a failed Newton solve is the signal of runaway; the
  solution stays bounded (1165 <!-- claim: hotspot_p0190_K --> K at 0.019 atm and
  625 K on 1500 cells, 1167 <!-- claim: hotspot_0190_converged_K --> K converged,
  below the adiabatic 1417 K) and Newton converges to it from a neighbouring
  solution.
- 2026-10-30: stated that the continuous Fig. 8 boundary came from bisection on
  reactor solves; it is the phase-plane back-integration, and the pymrm reactor
  checks criterion 1 at six wall temperatures.
- 2026-10-30: stated that the two criteria are indistinguishable at 625 K; there
  the first criterion's midpoint is 0.8 <!-- claim: mean_error_c1_625K_pct --> % and
  the second's 3.2 <!-- claim: mean_error_c2_625K_pct --> % above their exact values,
  and the exact critical pressures differ by
  0.9 <!-- claim: c2_below_c1_625K_pct --> %.
- 2026-10-30: stated that following the inlet pressure by continuation makes the
  critical value depend on the path; continuation agrees with independent solves
  to below 1e-6 <!-- claim: trace_vs_independent_K --> K at every traced point.
- 2026-10-30: printed the hot-spot grid error "at n_z = 1500" from the
  n_z = 1600 solve (3.8e-2 K); at n_z = 1500 it is
  4.0e-2 <!-- claim: hotspot_error_n1500_K --> K.
- 2026-12-22: stated that the paper's Fig. 8 is four curves through a handful of points
  and that the paper compares the criteria at a single wall temperature; the figure draws
  limits, mean and exact value of both criteria as curves from 600 to 700 K, and the page
  adds the percentages.
- 2026-12-22: presented the second criterion's curve (Eq. 18) as the locus of the inflexion
  points; it is the paper's simplification of that locus, and with the full locus the second
  criterion's critical pressure lies above the first's, by
  9 <!-- claim: inflexion_above_c1_625K_pct --> % at 625 K.
- 2026-12-22: advised passing the wall temperature as an array to a constructor that accepted
  one number only; `RunawayTube` takes a profile of shape `(n_z,)` together with an explicit
  inlet temperature `T0`.
- 2026-12-22: stated that the 30 example values are all the numbers printed in Section 6, and
  that the paper's integrations are fourth-order Runge-Kutta; Section 6 prints a few more,
  listed in the data sidecar, and the paper does not give the order.
- 2027-01-02: stated that the criteria carry over unchanged to another chemistry. The
  formulas do; the second criterion's upper limit can fall below its critical pressure at a
  high wall temperature or with weak cooling, in the base case by
  1.6 <!-- claim: c2_upper_below_critical_715K_pct --> % at 715 K.
- 2027-01-02: stated that each printed quantity used to check the parameter reading depends
  on the whole parameter table; t_w and T_M depend on `a` only, and none of them tests `u`.
- 2027-01-02: stated without a wall temperature that the first criterion marks the start of
  the sensitive region; that holds at 625 K, and at 700 K no steep climb follows up to twice
  the critical pressure.
