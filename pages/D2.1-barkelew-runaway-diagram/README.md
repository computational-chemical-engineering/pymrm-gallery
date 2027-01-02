# D2.1: Barkelew's runaway diagram

A cooled tubular reactor runs away when the heat it makes outruns the heat the
wall can take. For plug flow with constant properties, gas and catalyst at the same
temperature and partial pressure, one irreversible first-order reaction, a feed at the constant wall
temperature and a rate that rises exponentially with temperature, the balances
contain only two dimensionless groups, *N* (cooling) and *S* (adiabatic temperature
rise). **Under these conditions one chart holds the runaway boundary of every tube
that is long enough to contain the hot spot. For the base case computed here, at wall
temperatures of 600 to 700 K, its critical inlet partial pressure of the reactant is
within 4.1 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> % of the first of two
published criteria that keep the Arrhenius law, the net of two larger differences that
partly cancel, but up to 22 <!-- claim: chart_vs_crit2_max_dev_pct --> % above the
second in the simplified form that its authors use.** The chart is Barkelew's (1959);
this page rebuilds it from a paper that reprints it, Van Welsenaere and Froment (1970),
which also supplies the base case and both criteria.

- **Structures:** `S2` (plug flow with reaction)
- **Reference (the origin of the result, NOT consulted):** Barkelew (1959),
  Chem. Engng Prog. Symp. Ser. 55 37
- **Read from:** Van Welsenaere & Froment (1970), Chem Eng Sci 25(10) 1503–1516,
  doi:10.1016/0009-2509(70)85073-4; their §5 is a comparison with Barkelew and
  reprints his diagram as their Fig. 9
- **Also read:** Froment (1967), Ind. Engng Chem. 59(2) 18, p. 19 and 20 (reference 3
  of that paper): the definition of τ and another reprint of the diagram; Froment, De
  Wilde & Bischoff (2011), *Chemical Reactor Analysis and Design*, 3rd ed., p. 513 and
  514; Morbidelli & Varma (1982), AIChE J. 28(5) 705, Figs. 2 to 5
- **Runtime:** about 4 min
- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`
  (`Case`, the groups `n_group` and `s_group`, the quadrature `tau_max_phase`,
  the pymrm reduced tube `BarkelewTube` and `tau_max_pymrm`, the tangency
  functions, the back-integration `p0_crit_vwf`, the pymrm dimensional `Tube`
  and the marches `profile_ivp` and `blowup_z`), tested by `test_model.py`

## The reprint route, and what it does and does not licence

Barkelew's paper is pre-DOI, is not on disk and has no open-access route. It was
**not** consulted. The page is built from Van Welsenaere & Froment's
Section 5, which names his method, reproduces his diagram, says what his axes
mean, states the one numerical property of his critical locus, and applies its
own criterion in his notation. That satisfies the `AGENTS.md` test: the reprint
both *names* and *uses* the result.

What Section 5 does not supply is a formula for τ. Their notation list gives "*N*
dimensionless group defined by Barkelew" and nothing more. Most of the definition
follows from what Section 5 prints, and the rest is printed in Froment (1967):

- **From Section 5.** The *N/S* sentence fixes the cooling term as *Nτ* and the
  generation as *S y* e^τ, hence τ ∝ (T − T_w) with τ(T_w) = 0. The *S*
  sentence, the one that names the wall temperature, by feeding the reactants
  at it, plus their Eq. 32 gives S = a(ΔT)_ad/T_w². And their own printed
  τ_m = 1 for criterion 1 forces the exponent to be τ itself and not a multiple
  of it, because the maxima curve y ∝ τ e^(−λτ) peaks at 1/λ.
- **From Froment (1967, p. 19).** The temperature at which the Arrhenius exponent
  is linearised. a(T−T_w)/T_w² is the tangent at the wall, but the tangent at T_M
  and the chord from T_w to T_M satisfy the sentences of Section 5 equally. Froment
  prints τ = (E/RT_s²)(T − T_s), with T_s the coolant temperature, for the same
  diagram: the tangent at the wall.

The page also computes what that choice does, twice: as
a deliberate defect in the break table (1.767 <!-- claim: barkelew_vs_vwf_mean_dev_pct --> %
→ 7.210 <!-- claim: check3_TM_pct --> %), and against the
blow-up positions of their Fig. 10 (see below).

## Agreement

**The tangency hot spot against their stated 1.275.** Computed:
1.2879 <!-- claim: tau_m_tangency_S4 -->, 1.2763 <!-- claim: tau_m_tangency_S8 -->,
1.2547 <!-- claim: tau_m_tangency_S16 -->, 1.2293 <!-- claim: tau_m_tangency_S32 -->
at S = 4, 8, 16, 32, mean deviation
**1.575 <!-- claim: tau_m_tangency_mad_pct_drawn --> %** over the four curves
of their Fig. 9, **3.512 <!-- claim: tau_m_tangency_mad_pct_wide --> %** over S = 3
to 200, where it falls to 1.1622 <!-- claim: tau_m_tangency_S200 -->.
Nothing was fitted, and 1.275 does not enter the computation of the tangency. The
drift is no failure of the two groups: with the exponential rate law the critical
*N/S* is one function of *S* at every *S*. Reading it at τ_m = 1.275 instead of at
the tangency changes it by 1.1 <!-- claim: ns_change_tau1275_max_pct --> % at S = 3
and by less at the other 24 values of S up to 200 tried.

**The tangency is converged, not merely computed.** The envelope is located from
a difference in ln S over a step h, which carries an O(h²) truncation error; the
page Richardson-extrapolates the pair (0.01, 0.005) and a second pair
(0.005, 0.0025) confirms it to below 1e-4 <!-- claim: richardson_pair_gap_pct --> %.
This matters for the conclusion, not just the digits: the bias grows with S, in
the *same* direction as the drift, so a plausible fixed h = 0.04
would have read the fall from S = 4 to S = 200 as
-10.277 <!-- claim: drift_h004_pct --> % instead of
-9.764 <!-- claim: drift_converged_pct --> %, inflating the drift by
5 <!-- claim: drift_inflation_pct --> %.

**Barkelew's criterion against Van Welsenaere & Froment's.** Their critical
inlet pressures agree to **1.767 <!-- claim: barkelew_vs_vwf_mean_dev_pct --> %
mean, 4.057 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> % worst** over
T_w = 600–700 K, against their first criterion. The two
cross at **644.67 <!-- claim: tw_cross_K --> K** (a bracketed root-find): Barkelew
is more conservative below and less above. At 625 K the criterion-1
back-integration reproduces their printed 0.01651 atm to within its rounding,
**below 0.0303 <!-- claim: p0_crit_vwf_vs_printed_pct --> %**.

**The chart against the paper's other references.** Their Fig. 8 draws,
for both criteria, the critical value by integration, a lower and an upper limit and
the mean of the two. Against their second criterion, integrated in the
simplified form of their Eq. 18 that the paper uses, the critical inlet pressure of
the chart differs by -2.1 <!-- claim: chart_vs_crit2_min_dev_pct --> % to
+22.2 <!-- claim: chart_vs_crit2_max_dev_pct --> % over T_w = 600–700 K; with the full
locus of the inflexion points of the temperature along the tube, which `D2.2` computes
for the same wall temperatures, that criterion lies above the first and above the chart.
In practice: from 650 to 700 K there are inlet pressures that the chart calls safe and the
simplified second criterion calls runaway, so the chart is the less cautious of the two
there. With the full locus it is the other way round: the chart is the more cautious one.
Against the explicit lower limit of the first criterion (their Eq. 29) the chart allows
+11.0 <!-- claim: chart_vs_lower_limit_min_pct --> % to
+53.3 <!-- claim: chart_vs_lower_limit_max_pct --> % more. That limit lies below the
first criterion by construction. Their Example 1, at a wall temperature of 625 K, calls
it "entirely safe" (p. 1512). Their sentence "Barkelew's
predictions agree extremely well with these based upon the present methods" (p. 1512)
covers both criteria, their limits and the means; the chart is within 4.1 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> %
of the first and up to 22.2 <!-- claim: chart_vs_crit2_max_dev_pct --> % above the second in its
simplified form.

**And the disagreement factorises.** §5's comparison mixes two approximations.
Computing the intermediate case splits the difference in two; the product is exact,
and the split holds for the order in which the two steps are taken, the rate law
first and then the criterion:

| T_w | rate law alone | criterion alone | total |
|---|---|---|---|
| 600 K | -5.05 <!-- claim: rate_law_alone_dev_pct_600K --> % | +2.82 <!-- claim: criterion_alone_dev_pct_600K --> % | −2.38 % |
| 650 K | −6.19 % | +6.99 % | +0.36 % |
| 700 K | -7.70 <!-- claim: rate_law_alone_dev_pct_700K --> % | +12.73 <!-- claim: criterion_alone_dev_pct_700K --> % | +4.06 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> % |

Opposite signs at all 21 <!-- claim: decomposition_opposite_sign_count --> wall
temperatures, and the total smaller in magnitude than both components at all
21 <!-- claim: decomposition_total_smaller_count --> of them. The two errors partly cancel, so for
this tube the chart agrees with the first criterion better than either approximation does alone. Section 5
states both directions; Froment (1967, Fig. 2) shows the rate-law part as hot spot against inlet temperature for a similar tube; the page adds both sizes in the critical inlet partial pressure and the partial cancellation.

**pymrm against an independent route.** The finite-volume reactor and an
adaptive phase-plane quadrature that never forms a grid, and that transcribes
the reduced model separately rather than calling into it, agree to
**0.260 <!-- claim: cross_method_mean_pct --> %** at n_zeta = 1600, converging at
first order (first-order upwind, as expected). The dimensional pymrm tube of
their Fig. 3 is 0.86 <!-- claim: tube_dev_n2000_worst_pct --> % below the marched
hot spot in the steepest case on 2000 cells, and converges onto it under
refinement: the Richardson value from 8000 and 16000 cells lies
below 0.05 <!-- claim: tube_richardson_vs_march_K --> K from it.

**Morbidelli and Varma's critical curves are another event.** They call a tube
critical when the temperature against conversion first gets an inflexion before the hot
spot (their p. 707), a later point than the tangency. The page reproduces two of
the critical values that they print, 14.31 <!-- claim: mv_fig4_critical_S --> (Fig. 4) and
12.49 <!-- claim: mv_fig5_critical_S --> (Fig. 5), both on p. 710, to within the rounding
of their last digit. At the *N* of the tangency their critical *S* is
44 <!-- claim: mv_excess_S4_pct --> % higher at S = 4 and
7 <!-- claim: mv_excess_S16_pct --> % higher at S = 16 (first order, exponential rate
law).

## Provenance: tier 6, not experimental

Barkelew's chart correlates his own numerical integrations; every Van Welsenaere
& Froment number is likewise their own computed value. Their paper contains no
experiment (Barkelew's was not read). **No figure was digitised into the committed data**: the only
values in the CSVs from Figs. 9 and 10 are labels printed inside them.

One measurement was taken off a curve, and it is quarantined. The four positions
at which the Fig. 10 profiles leave the printed 800 K axis test the linearisation
temperature independently of the printed definition. They were
measured by `queue_cases/D2.1/review/extract_figure10.py` (0.4082, 0.4725,
0.5448, 0.7555 m), the page computes 0.4090, 0.4613, 0.5398, 0.7511 m (0.2 to
2.4 <!-- claim: fig10_page_worst_dev_pct --> %), and the
alternatives tried fail qualitatively: the T_M tangent never reaches 800 K in
3 <!-- claim: fig10_TM_tangent_no_runaway --> of the four cases, the chord in
2 <!-- claim: fig10_chord_no_runaway -->, and dropping the square (a deliberate
defect) ignites every case at the inlet, within
0.27 <!-- claim: fig10_square_z_max_mm --> mm. **This is awaiting the maintainer's visual
review** of the numbered overlay in `review/`; until then the page presents it
as an indication, the case file carries a non-blocking follow-up, and nothing
else on the page depends on it. The definition of τ stands on the printed
sentences either way.

## What the page adds

Section 5 reports that τ_m at the tangency was "very close to" 1.275 and gives no
values per curve. Here the envelope is computed as the locus of tangency points and
extrapolated to zero step size, so τ_m has a value at every S: it falls above S ≈ 4,
and 1.275 is a good summary of the four curves of Fig. 9 and a less good one at
larger S. Froment (1967, Fig. 1) reprints the diagram with S = 2 and 64 as well; the
page covers S = 3 to 200. The page also separates the two approximations §5's
comparison mixes, the tangency criterion and the exponential rate law. Section 5
states the direction of each, and Froment (1967, Fig. 2) shows the rate-law part as hot
spot against inlet temperature for a similar tube; the page adds both sizes in the
critical inlet partial pressure and shows that they partly cancel for the base case.

## What the checks cannot see: measured, not asserted

The notebook prints a deliberate-break table and, separately, a table of the
defects the checks are *blind* to. Four results matter to anyone reading a
headline number:

1. **The 1.275 check is blind to the dimensional groups.** Linearising the rate
   about T_M instead of T_w moves the critical-pressure comparison from
   1.767 <!-- claim: barkelew_vs_vwf_mean_dev_pct --> % to
   7.210 <!-- claim: check3_TM_pct --> %, and leaves the 1.275 check the
   *identical computation*: the
   reduced system contains no reference temperature.
2. **It is nearly blind to the reaction order too.** Second order in the
   reactant leaves it better than the baseline. Over orders 0.5 to 2 the
   tangency hot spot stays within 1.211 <!-- claim: order_tau_min -->–1.315 <!-- claim: order_tau_max -->
   for S = 4 to 32,
   so their 1.275 characterises the exponential temperature dependence and
   almost nothing else. The abscissa of the tangency does move, by a factor
   2.24 <!-- claim: order_abscissa_factor_S4 --> at S = 4, so the chart itself is
   order-specific even though that one number is not: at S = 4 order one half needs
   37 <!-- claim: order_half_vs_first_ns_S4_pct --> % more *N/S* than the first-order
   chart gives.
3. **The critical-pressure check does not move at all under a rescaling of B.**
   That is structural: p⁰ ∝ 1/B on both sides, so it says nothing whatever about
   (−ΔH), ρ_b or p_B⁰. It is also nearly blind to C: the c_p × ρ_g trap below
   moves it from 1.767 % only to 2.012 <!-- claim: check3_cp_trap_pct --> %,
   inside anything a reader would call agreement. The check that catches that
   trap is the parameter reading, which goes from
   0.090 <!-- claim: check5_worst_pct --> % to
   22.66 <!-- claim: check5_cp_trap_pct --> %.
4. **One break row is printed because it cannot fail.** Dropping the square in
   τ = a(T−T_w)/T_w² multiplies p⁰ by exactly 1/T_w and nothing else, so its
   99.8 <!-- claim: square_dropped_pct --> % is arithmetic: the page reproduces the same number from the
   baseline table without re-running an ODE. It tests nothing about the
   definition of τ.

The check on the pymrm route, by contrast, has more power than a reader might
assume: the two routes do **not** share a `reaction` function, and injecting a
flipped cooling sign or a 10 % error in `BarkelewTube.reaction` alone makes the
pymrm solve fail: with the sign flipped Newton breaks down on a singular
Jacobian at S = 4 and does not converge at S = 8, 16 and 32; with S 10 % high it
does not converge at S = 16 and 32. The check cannot be completed.

## Two traps, both inherited from `D2.2`

1. **`c_p` is printed as kcal/m³·°C: it is already volumetric.** Multiplying by
   `rho_g` changes `C = 2U/(c_p R)` and `B` by 1.293 and moves the boundary. It
   is caught by the parameter reading (check 5: ln K −2.0568 → −1.7999 against
   the printed −2.055, and the adiabatic rise off by 22.66 <!-- claim: check5_cp_trap_pct --> %),
   not by the critical-pressure comparison, which barely notices.
2. **The Elsevier full-text API is useless for numbers here.** It discards the
   1970 mid-dot decimal separator: `1275` for 1.275, `001651` for 0.01651. It is
   excellent for prose (it is how §5 was located), and every number was read
   from a 600 dpi page render.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/D2.1-barkelew-runaway-diagram/index.py   # after editing index.py
python scripts/run_kernels.py pages/D2.1-barkelew-runaway-diagram
GALLERY_OFFLINE=1 python -m pytest -q pages/D2.1-barkelew-runaway-diagram/test_model.py
```

No PDF is needed to rebuild: both datasets are committed CSVs. The PDF *is*
needed to re-run `review/extract_figure10.py`, which is review material and not
part of the page build.

## See also

[`D2.2`](../D2.2-van-welsenaere-froment-runaway/) is the other half of the same
paper, the explicit closed-form criteria in dimensional variables. The two pages
answer the same question. From 600 to 700 K the critical inlet partial pressure of
the chart differs from their first criterion, taken by integration, by
-2.4 <!-- claim: barkelew_vs_vwf_min_dev_pct --> % to
+4.1 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> %, and from their second
criterion, in the simplified form the paper uses, by
-2.1 <!-- claim: chart_vs_crit2_min_dev_pct --> % to
+22.2 <!-- claim: chart_vs_crit2_max_dev_pct --> %; with the full locus of the
inflexion points of the temperature along the tube, which `D2.2` computes, that criterion
lies above the first and above the chart. The chart is
11.0 <!-- claim: chart_vs_lower_limit_min_pct --> % to
53.3 <!-- claim: chart_vs_lower_limit_max_pct --> % above the explicit lower limit of the
first criterion, which their Example 1, at 625 K, calls entirely safe.

## Corrections

- 2027-01-02: stated that the chart was within 4.1 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> %
  of "a criterion that keeps the Arrhenius law". The paper has two such criteria and
  the 4.1 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> % is against the first; against the second, in
  the simplified form the paper uses, the chart is up to
  22.2 <!-- claim: chart_vs_crit2_max_dev_pct --> % above.
- 2027-01-02: stated that the two pages "disagree by a few percent in a direction that
  depends on the wall temperature". The few percent hold for the first criterion only: against the
  second criterion the chart differs by -2.1 <!-- claim: chart_vs_crit2_min_dev_pct --> % to
  +22.2 <!-- claim: chart_vs_crit2_max_dev_pct --> %, and against the explicit lower
  limit of the first criterion by +11.0 <!-- claim: chart_vs_lower_limit_min_pct --> % to
  +53.3 <!-- claim: chart_vs_lower_limit_max_pct --> %.
- 2027-01-02: stated that "one chart holds the runaway boundary of every tube" for
  "one irreversible first-order reaction, a feed at the constant wall temperature and a
  rate that rises exponentially with temperature". The paper's model also has gas and
  catalyst at the same temperature and partial pressure, and the chart holds for a tube long enough to
  contain the hot spot.
- 2027-01-02: offered Morbidelli and Varma's curves as "critical curves for other feed
  temperatures" beside this chart. The definition of runaway that they use is an inflexion of
  the temperature against conversion before the hot spot, a later point than the tangency: at the *N* of the tangency their critical
  *S* is 44 <!-- claim: mv_excess_S4_pct --> % higher at S = 4 and
  7 <!-- claim: mv_excess_S16_pct --> % higher at S = 16.
- 2026-12-23: stated that the exponential rate law is wrong in the unsafe direction.
  It overestimates the rate above T_w, so on its own it predicts runaway too early:
  the critical inlet pressure is -5.05 <!-- claim: rate_law_alone_dev_pct_600K --> %
  off at 600 K and -7.70 <!-- claim: rate_law_alone_dev_pct_700K --> % at 700 K, on the
  safe side.
- 2026-12-23: presented the drift of τ_m with S as a limit of the collapse onto two
  groups. The reduction to N and S is exact for the exponential rate law at every S;
  only the ordinate of the critical point drifts, and the critical N/S changes by
  1.1 <!-- claim: ns_change_tau1275_max_pct --> % at S = 3, and by less up to S = 200,
  when 1.275 is used throughout.
  The two groups fail when the Arrhenius law is kept.
- 2026-12-23: the Reuse advice called the chart far more general than first order.
  Only τ_m barely moves with the order; at S = 4 the critical N/S is
  37 <!-- claim: order_half_vs_first_ns_S4_pct --> % higher for order one half and
  changes by -39 <!-- claim: order_two_vs_first_ns_S4_pct --> % for second order.
- 2026-12-23: stated that Barkelew drew four curves, S = 4 to 32. Those are the curves
  of Van Welsenaere & Froment's Fig. 9; Froment (1967, Fig. 1) shows six, S = 2 to 64.
- 2026-12-23: stated that nothing printed settles the linearisation temperature in τ.
  Froment (1967, p. 19), reference 3 of the paper, prints τ = (E/RT_s²)(T − T_s) with
  T_s the coolant temperature, which is the definition used here.
- 2026-10-30: stated that dropping the square from τ makes the exponent so steep
  that nothing runs away, the hottest of the four Fig. 10 cases 1.5 K above the
  wall; that was a march in z' stopping on a step below floating-point spacing.
  Every case ignites at the inlet and reaches 800 K within
  0.27 <!-- claim: fig10_square_z_max_mm --> mm (phase-plane integration).
- 2026-10-30: stated that a flipped cooling sign or a 10 % error in S in
  `BarkelewTube.reaction` sends check 4 to `inf` (the solve "diverges"); the
  Newton solve breaks down on a singular Jacobian (flipped sign, S = 4) or stops
  without converging (the other cases), and is now reported as a failed solve,
  not as a number.
- 2026-10-30: stated that the parameter reading goes from 0.090 % to 12.4 %
  under the c_p × ρ_g trap; that applied the trap to C only. Applied where c_p
  enters (B and C) it gives 22.66 <!-- claim: check5_cp_trap_pct --> %.
- 2026-10-30: read Barkelew's critical S off an interpolant through 13 tangencies
  instead of solving for it at each wall temperature. Solved directly: mean
  deviation 1.767 <!-- claim: barkelew_vs_vwf_mean_dev_pct --> % (stated 1.774 %),
  worst 4.057 <!-- claim: barkelew_vs_vwf_worst_dev_pct --> % (4.080 %), crossing at
  644.67 <!-- claim: tw_cross_K --> K (645.1 K), rate law alone at 600 K
  -5.05 <!-- claim: rate_law_alone_dev_pct_600K --> % (-5.06 %), criterion alone at
  700 K +12.73 <!-- claim: criterion_alone_dev_pct_700K --> % (+12.76 %), the T_M
  linearisation 7.210 <!-- claim: check3_TM_pct --> % (7.221 %).
- 2026-10-30: the Reuse advice said the validation section already changes
  `reaction` to another reaction order; it does so in the quadrature route
  (`tau_max_phase(order=...)`), not in `BarkelewTube`.
- 2027-01-02: stated that one lost decimal point anywhere in the parameter table breaks all
  four printed quantities that check its reading; t_w and T_M depend on `a` only, and none
  of the four tests the velocity `u`.
