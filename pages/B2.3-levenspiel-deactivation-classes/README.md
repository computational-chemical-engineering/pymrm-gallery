# B2.3: Levenspiel's four deactivation classes: what one run hides and a second run shows

**Catalog ID:** `B2.3` · **Section:** B · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S1`, `S5` · **Data tier:** 6 (model-defining equations
transcribed from the source; **the source publishes no data**)

**One run at one flow rate hardly shows what deactivates a catalyst: in a
stirred reactor, decay caused by the reactant (parallel) and decay caused by the
product (series) can give the same conversion history, and in a batch or a
packed bed the wrong class still fits to
0.0022 <!-- claim: sep_plug_best_pair --> RMS in conversion or better. A second
run at half the flow rate (in a batch, half the fluid) tells these two apart if
the order of the main reaction is known: one set of constants for both runs then
leaves at least 0.016 <!-- claim: two_runs_smallest --> in all three reactors. A
poison in the feed that is used up still looks like parallel decay after both
runs, and shows in a third run with another poison content or another reactant
content of the feed. In a packed bed the spent catalyst also tells, because only under
series decay does the inlet stay fully active. These results are for first-order
rates, runs of three decay times, and a conversion on fresh catalyst of
0.60 <!-- claim: fresh_conversion_mixed --> to
0.78 <!-- claim: fresh_conversion_plug --> in the first run.**

Reproduces Octave Levenspiel, "Experimental Search for a Simple Rate Equation
to Describe Deactivating Porous Catalyst Particles", *Journal of Catalysis*
**25**(2) 265–272 (1972), doi:10.1016/0021-9517(72)90227-8, the paper that
sets out the four broad classes of catalyst deactivation (parallel, series,
side-by-side, independent) as $n$th-order kinetics with $n'$-order, $d$-order
decay, and asks *"whether experiments can be devised so as to give simply the
orders and rate constants of these equations"*.

**This is Levenspiel the author, not Levenspiel the book.** *Chemical Reaction
Engineering* is a different work (this paper cites its 2nd edition, Chap. 15,
as its own ref. 3). Its 3rd edition (1999) is used here for one comparison only:
it prints eq. (24) in corrected form.

Built from the 300 ppi CCITT-G4 scan. The OCR text layer is badly damaged
("detrrmination", "ordrrs", "particlrs", "parallrl", "rractor") and was used
for nothing: every symbol, subscript, prime and exponent was read from a
cropped native-resolution render at glyph scale, which matters because the
paper turns on telling $n$ from $n'$, $k$ from $k'$ from $k_d$ from $k'_d$, and
$C_{\rm A}$ from $C_{\rm R}$ from $C_{\rm P}$.

**There is no data in this source, and none is used.** All eight pages were
rendered at native resolution and read: there is no table anywhere, and
Figs. 2–6 are schematic test plots with unlabelled axes and no tick values
(Fig. 6's own caption: "A straight line on this plot indicates that the guessed
order of deactivation is correct"). No measured order is compared against,
because none is reported.

## What the page shows

- **All four batch-solids devices are exactly degenerate somewhere: five
  identity families, and each collapse is algebra, not a numerical near-miss.**
  The sharpest is the constant-flow mixed reactor: its performance relation
  makes $C_{\rm R} = \kappa\,C_{\rm A}^{\,n}\,a$ *exactly* at every instant, so
  **series deactivation of order $(n', d)$ is identical to parallel
  deactivation of order $(n n',\, d+n')$**, same observable at every time of one run at one flow
  rate, any $n$. Over nine $(n, n', d)$ combinations the two differ by below
  1e-8 <!-- claim: degen_mixed_series_is_parallel --> at the production
  integrator tolerance (rtol 1e-9), and by below
  1e-11 <!-- claim: degen_mixed_series_is_parallel_rtol1e-13 --> at rtol 1e-13:
  the residual is the integrator's. The held-$C_{\rm A}$ device makes parallel,
  series and independent literally the same equation (below
  1e-12 <!-- claim: degen_constC_par_ser_ind -->, round-off), and at $d = 1$
  side-by-side joins them. Wherever the poison profile equals the reactant
  profile ($d = 1$, $n' = n$, $\sigma = \kappa/\lambda$), side-by-side **is**
  parallel with the same constants, in the batch, in the mixed reactor *and in
  the plug-flow bed* (below 1e-12 on the condition in each, 1.66e-2 <!-- claim: degen_batch_sbs_off_condition -->
  off it). And with $\sigma$ left
  free, at $n = n' = d = 1$ the poison profile is a *power* of the reactant
  profile, so **side-by-side with any $\sigma$ is parallel with
  $n' \to \lambda\sigma/\kappa$**: below 1e-7 <!-- claim: degen_sbs_is_parallel_famB_batch -->
  in the batch and below
  1e-8 <!-- claim: degen_sbs_is_parallel_famB_plug --> in the bed (integrator
  tolerances) over $\sigma$ = 0.2–3, against 1.2e-1 <!-- claim: degen_sbs_is_parallel_famB_mixed -->
  and 3.5e-1 <!-- claim: degen_sbs_is_parallel_famB_constC -->
  in the two well-mixed
  devices, where it correctly fails. $n' = 0$ collapses all four everywhere
  (0.0 exactly), which is the paper's own statement. **The bed is therefore
  *not* "the only device that is not exactly degenerate".** What the bed and
  the batch keep, and the two well-mixed devices do not, is a distinction
  between parallel, series and independent; what the bed alone has is a
  spatial coordinate. The batch loses parallel against independent at
  $\kappa = \lambda$ ($n = n' = d = 1$), where $a = c$ and the decay is
  independent decay of second order (below
  1e-8 <!-- claim: degen_batch_par_is_ind -->).
- **A second run at another flow rate removes most of that.** The relabelled
  constant $k_d\kappa^{n'}$ contains the flow rate. With the flow rate halved,
  the reaction order known and one set of constants for both runs, a series truth fitted by parallel leaves
  2.59e-2 <!-- claim: two_runs_mixed_ser_vs_par --> RMS in the mixed reactor,
  1.83e-2 <!-- claim: two_runs_batch_ser_vs_par --> in the batch and
  4.26e-2 <!-- claim: two_runs_plug_ser_vs_par --> in the bed; a parallel truth
  fitted by series leaves 4.27e-2 <!-- claim: two_runs_mixed_par_vs_ser -->,
  1.69e-2 <!-- claim: two_runs_batch_par_vs_ser --> and
  6.10e-2 <!-- claim: two_runs_plug_par_vs_ser -->. Independent decay is the
  $n' = 0$ member of both, so it fits no better. Side-by-side keeps its parallel
  twin at any flow rate in the batch and the bed (below
  1e-8 <!-- claim: sbs_twin_half_flow_plug --> in the bed), and in the mixed
  reactor one refitted parallel set describes both runs to
  2.1e-4 <!-- claim: two_runs_mixed_sbs_vs_par --> RMS; doubling the poison
  content of the feed separates them by up to
  0.32 <!-- claim: sbs_twin_double_poison_plug --> in conversion in the bed and
  0.21 <!-- claim: sbs_twin_double_poison_batch --> in the batch, and doubling
  the reactant content at the same poison content by up to
  0.46 <!-- claim: sbs_twin_double_reactant_plug --> and
  0.30 <!-- claim: sbs_twin_double_reactant_batch -->, against the same parallel
  constants. Refitted constants are the harder test. Over the first run and one
  with the poison doubled, one parallel set still leaves an RMS of about
  0.064 <!-- claim: sbs_refit_poison_smallest --> or more in the three reactors. Over
  the first run and one with the reactant doubled it leaves only
  1.0e-4 <!-- claim: sbs_refit_reactant_batch --> in the batch,
  4.0e-4 <!-- claim: sbs_refit_reactant_mixed --> in the mixed reactor and
  1.9e-3 <!-- claim: sbs_refit_reactant_plug --> in the bed, because parallel decay
  with $n' = 0$ does not respond to the reactant content either. A third run at half
  the flow rate removes that: one set then leaves about
  0.016 <!-- claim: sbs_refit_reactant_flow_smallest --> or more.
- **The reaction order must be known for that, and a batch cannot give it.** The
  fits above take $n$ as known. In the bed and the mixed reactor the conversions
  on fresh catalyst at the two flow rates give it. In a batch they do not, since
  both runs start at $C_{\rm A0}$, and there an unknown $n$ undoes the result:
  for first-order reaction with parallel decay, a reaction of order 0.5 with
  series decay leaves only 3.2e-3 <!-- claim: two_runs_batch_free_n --> RMS over
  both runs. What separates which pair:

  | pair | experiment | separates |
  |---|---|---|
  | parallel / series | one run | no (wrong class within 0.0022 <!-- claim: sep_plug_best_pair --> RMS in the bed) |
  | parallel / series | second flow rate, $n$ known | yes (at least 0.016 <!-- claim: two_runs_smallest -->, all three reactors) |
  | parallel / series | second flow rate, $n$ free, batch | no (3.2e-3 <!-- claim: two_runs_batch_free_n -->) |
  | side-by-side / parallel | second flow rate, batch and bed | no |
  | side-by-side / parallel | second flow rate, mixed reactor | no (2.1e-4 <!-- claim: two_runs_mixed_sbs_vs_par -->) |
  | side-by-side / parallel | second run, other poison content | yes (about 0.064 <!-- claim: sbs_refit_poison_smallest --> or more, all three reactors) |
  | side-by-side / parallel | second run, other reactant content | no (leaves 1.9e-3 <!-- claim: sbs_refit_reactant_largest --> in the bed, less in the other two) |
  | side-by-side / parallel | other reactant content and a second flow rate | yes (about 0.016 <!-- claim: sbs_refit_reactant_flow_smallest --> or more, all three reactors) |
- **Separability of one run measured, not asserted: 64 fits, and little is
  separable.** Every class is fitted to every other class's response with all
  its parameters free ($\kappa$, $\lambda$, $d$, $n'$, and $\sigma$ for
  side-by-side), and the residual it cannot remove is reported. At $\kappa$ = 1.5,
  $\lambda$ = 3, **one of the twelve (truth, candidate) pairs lies above a
  systematic error of 0.2 conversion percentage points, in one of the four
  devices** (plug flow,
  parallel vs independent, 2.20e-3 <!-- claim: sep_plug_par_vs_ind -->).
  Parallel vs series in a bed is 8.07e-4 <!-- claim: sep_plug_par_vs_ser -->:
  less than a tenth of a percentage point. A run twice as long also separates
  parallel from series in the bed
  (2.2e-3 <!-- claim: one_run_plug_par_vs_ser_k1.5_l6 -->). Against independent
  random errors of the same size the 41 readings together count
  ($\Delta\chi^2 = 41 D^2/s^2$): the batch then does refute parallel for a series
  truth (32 <!-- claim: evidence_batch_ser_vs_par -->), and the bed's parallel
  against series gives 7 <!-- claim: evidence_plug_par_vs_ser -->. **44 of the 64 entries have an exact
  identity behind them and the matrix reports min(fit, identity twin), not the
  fit**: on one of those (plug flow, independent truth, series candidate) the
  multistart alone falls into a wrong basin 1.31e-3 <!-- claim: sep_optimiser_worst_overstatement -->
  short of a minimum that is
  exactly zero. The error is in the safe direction and moves no verdict, but
  printed as a fit it would have read as a measured separation.
- **The diagonal checks the fitter, and a profile measures what eq. (6) can
  return.** A class fitted to its own response has exact minimum zero. For
  parallel, series and independent the seed grid contains the truth, so those
  diagonal fits only evaluate it; the side-by-side fit starts off the truth and
  gets below 1e-9 <!-- claim: sep_stall_worst --> on every device, six orders
  below the instrument resolution. That the five constants of eq. (6) trade
  against each other is measured with a profile: holding $d$ anywhere in
  [0.5, 1.5] in either device, or $n'$ anywhere in [0.5, 1.5] (mixed flow), the
  other four refit to an RMS residual below 2e-4 <!-- claim: sep_profile_d_mixed -->,
  a tenth of the conversion resolution,
  while +1 % on any single constant with the others held at the truth costs at
  least 3.9e-4 <!-- claim: sep_stall_1pct_cheapest_batch -->.
- **Within one run the best discriminator is the profile, not the effluent, and
  both inlet values are exact.** At the feed face $c = 1$, so $C_{\rm R} = 0$: the
  series inlet **never decays at all** ($a \equiv 1$), and the parallel inlet
  is $a = e^{-\lambda\theta}$ = 0.049787 <!-- claim: bed_a_inlet_end_par -->.
  The finite-volume first cell centre approaches each at first order, so the
  200-cell cell-centre reading is not reported as the inlet activity. The
  outlet activity is read on the outlet face (second order in space, observed
  orders 1.9985 <!-- claim: bed_a_outlet_space_order_par --> parallel and
  2.0017 <!-- claim: bed_a_outlet_space_order_ser --> series between the last
  grids) and extrapolated twice, in space and then in time,
  because the space extrapolation at a fixed step count is still time-limited
  by 9.8e-6 <!-- claim: bed_a_outlet_time_bias_par --> (parallel). The doubly
  extrapolated outlets, 0.19017 <!-- claim: bed_a_outlet_end_par --> and
  0.17711 <!-- claim: bed_a_outlet_end_ser -->, meet the quadrature route,
  which has a node at the outlet and shares no operator with the bed, to below
  1e-7 <!-- claim: bed_a_outlet_vs_quadrature_par -->, so the gradient
  reverses sign (+0.1404 <!-- claim: bed_profile_contrast_par --> vs
  -0.8229 <!-- claim: bed_profile_contrast_ser -->): the activity rises along the bed for
  parallel decay and falls for series, the reverse of the deposit. One assay of
  the spent catalyst reads that off. The profile singles out series. A flat
  one means independent decay, or a poison in the feed in such excess that its content
  hardly falls along the bed. Parallel and side-by-side have the same inlet activity
  and, at $n = n' = d = 1$, the same profile (below
  1e-8 <!-- claim: bed_profile_sbs_vs_parallel_twin -->). This is `B2.2`'s result that parallel coke descends
  along the bed and consecutive coke ascends, reached from the opposite direction, with `B2.2`'s own numbers
  carried (loaded from its claims): its *within-bed* parallel coke contrast at
  its operating point needs assays better than 10 % with two half-bed samples, a different quantity from
  the inlet activity used here, and the page says so.
- **The mixed-reactor degeneracy has an analytic boundary, and the measurement
  shows what it is worth.** The parallel-to-series relabelling needs
  $d_s = d - n'/n \ge 0$, and $d$ is an *order*, so below $d = n'/n$ no exact
  twin exists. Measured, with the twin evaluated directly where it exists: at
  or above the line the best impersonation is below 1e-8 <!-- claim: mixed_boundary_worst_inside -->;
  below it the residual grows
  smoothly: below 1e-3 <!-- claim: mixed_boundary_np1_d0.75 --> at
  $d - n'/n = -0.25$, 4.0e-3 <!-- claim: mixed_boundary_np1_d0.25 --> at
  −0.75, and it crosses 2e-3 between −0.25 and −0.5. The line is a prediction
  about *exactness* and it holds; it is not a prediction about measurability,
  and the $(n' = 2, d = 1.5)$ row (half a unit below the line, still fitted to
  below 1e-4 <!-- claim: mixed_boundary_np2_d1.5 -->) shows why.
- **Levenspiel's recommended device does exactly what he says, and the page
  prices what that costs.** Holding $C_{\rm A}$ by lowering the flow rate gives
  $d$ cleanly from the shape of $\tau'(t)$ (eqs. (28)–(31) reproduce to
  round-off at $d$ = 0, 1, 2, 3) but *because* it decouples, a single run
  cannot name the class at all. One way to the class is a set of runs at
  different held levels, and the span is root-found: with $k'_d$ known to 5 % the held levels must span
  0.204 <!-- claim: constC_span_needed_prec5pct --> in $C_{\rm A}/C_{\rm A0}$;
  at 2 %, 0.111 <!-- claim: constC_span_needed_prec2pct -->. **That 0.204 is an
  order, not a design constant**: it depends on two choices the paper never
  prints (where the level set starts and how many levels it has), and
  root-finding at 5 % over $C_{\rm LO}$ = 0.05–0.40 and 3–9 levels gives
  0.073 <!-- claim: constC_span_prec5pct_min --> to
  0.382 <!-- claim: constC_span_prec5pct_max -->, monotone in the starting
  level. Two runs at the same $C_{\rm A}$ and the same poison content with a
  different reactant feed single out series decay: only there does $k'_d$ rise with
  the feed. A feed 20 % richer changes it by a factor
  1.333 <!-- claim: constC_feed_ratio_series --> under series decay (at
  $C_{\rm A} = 0.4\,C_{\rm A0}$, $n' = 1$) and by a factor
  0.81 <!-- claim: constC_feed_ratio_sbs --> when a poison is used up
  ($\sigma = 0.8$, $d = 1$); under parallel or independent decay it does not change.
- **One knob, two constraints, with an exact blind spot at $d = 1$.** With a
  poison that is consumed, holding $C_{\rm A}$ does not hold $C_{\rm P}$. But
  the consumption rate goes as $a^{d-1}$, so at $d = 1$ it is *constant* and
  the Fig.-6 line stays straight however much poison is consumed (bias below
  1e-7 <!-- claim: constC_sbs_bias_at_d1_max --> for every $\sigma$ up to 20).
  At $d = 2$ the drift is real: the recovered order is
  1.383 <!-- claim: constC_sbs_recovered_d_base --> instead of 2 at the base
  $\sigma$ = 0.8, 5 % bias is reached at $\sigma$ =
  0.076 <!-- claim: constC_sbs_sigma_for_bias -->, and the worst over the
  scanned range is 49 % <!-- claim: constC_sbs_bias_max_scanned -->. At $\sigma = 0$ the
  poison is in excess, so holding $C_{\rm A}$ also holds $C_{\rm P}$, and the
  order comes back unbiased (below 1e-7 <!-- claim: constC_sbs_bias_sig0 -->).
  Levenspiel's instruction for eq. (6) is another one: "keep $C_{\rm P}$
  constant", with $C_{\rm A}$ the conditional extra (p. 271; both sentences are
  rows of the claims CSV and both are quoted in full on the page). With a consumed
  poison $C_{\rm A}$ then drifts, and the Fig.-6 plot of $\tau'$ returns
  $2 - 1/d$: 1.500 <!-- claim: constP_tau_recovered_d2 --> for a true 2 and
  1.667 <!-- claim: constP_tau_recovered_d3 --> for a true 3. With the activity
  computed from the reactor balance and the measured $C_{\rm A}$ the order comes
  back as 2.000 <!-- claim: constP_balance_recovered_d2 --> and
  3.000 <!-- claim: constP_balance_recovered_d3 --> (the reaction order $n$
  known). The paper gives the Fig.-6 plot for constant $C_{\rm A}$ only (caption
  of Fig. 6).
- **PRINTED DEFECT, reported not repaired:** eq. (24) prints
  $\ln\tau' = k_dt + \ln\!\big(\tfrac{1}{k_d}\ln\tfrac{C_{\rm A0}}{C_{\rm A}}\big)$
  where the paper's own eq. (21), one line above, requires $1/k$. The residual
  is **exactly $\ln(k_d/k)$**, and $1/k_d$ is dimensionally impossible inside
  $\ln\tau'$. It shifts the intercept of the Fig.-5 test plot, i.e. the
  recovered $k$, and leaves the slope and hence $k_d$ untouched. Levenspiel's own
  textbook has the corrected form (*Chemical Reaction Engineering*, 3rd ed.,
  1999, eq. 31, p. 482).
- **The pymrm bed, and the paper's pseudo-steady assumption priced.** The
  finite-volume bed (`ConvFluxTVD` with the van Leer limiter, one `newton`
  solve per fluid profile, the outlet read on the extrapolated outlet face)
  meets the quadrature at second order in space on two frozen profiles and two
  reaction orders, and in the full march each axis is second order with the
  other axis's error cancelled (Heun orders from
  1.991 <!-- claim: bed_time_order_heun_min --> to
  1.998 <!-- claim: bed_time_order_heun_max -->; Euler from
  1.0007 <!-- claim: bed_time_order_euler_min --> to
  1.0035 <!-- claim: bed_time_order_euler_max -->). The
  same discrete equations solved by van Leer deferred correction agree to
  below 1e-11 <!-- claim: bed_route_gap_march -->. At production settings the
  bed lands 1.53e-6 <!-- claim: bed_vs_quadrature_production --> from the
  quadrature in conversion (largest over the observation times after the fresh
  bed), far below the resolution the verdicts are read at,
  which is what licenses the sweep to run on the quadrature. Retaining the fluid
  accumulation term the paper drops on p. 269, the cost is first order in
  $\varepsilon$ (slope 1.000 <!-- claim: pseudo_steady_cost_slope -->) and
  crosses a 0.2 % conversion resolution at $\varepsilon^*$ =
  4.30e-3 <!-- claim: pseudo_steady_eps_star -->, a run of about 4 minutes for
  a 1 s fluid residence time at $\lambda$ = 3, of the same order as the paper's
  rule in words ("Deactivation in the order of minutes or longer can use the fixed batch of
  solids", p. 267).
- **The printed structure proved.** 26 symbolic identities re-derive
  eqs. (12)–(32) and Fig. 6's slope and intercept from the predecessors the
  paper derives them from, with zero nonzero residuals; each device
  additionally meets the paper's own closed forms: eq. (15) to below 1e-7 <!-- claim: eq15_maxdev -->
  (integrator tolerance), eq. (19) and
  eqs. (28)–(31) to round-off, and eq. (22) to 3.0e-6 <!-- claim: eq22_maxdev_pymrm -->
  *on the pymrm bed* (its discretisation
  error).

## Fit vs test

Nothing on this page is fitted to any measurement and nothing is validated
against one: the source reports none. Every number is exact reproduction of
printed algebra, an exact algebraic identity between the printed rate forms, or
a computed property of those forms in a reactor. **Direction matters and is
stated on the page:** a separability number is the *minimum* misfit of a wrong
class, and an optimiser returns an upper bound on a minimum, so the
"not separable" results are proofs and the "separable" results mean "no better
fit was found". Where the two disagree the identity wins, in the matrix
itself: every entry is min(fit, identity twin), 44 of the 64 have a twin, and
the one entry where the fit alone stops short is printed side by side with what
the algebra gives.

## Files

- `index.py`: the page source (jupytext percent format), paired with
  `index.ipynb`.
- `model.py`: the four contactings (`run_batch`, `run_mixed`, `run_const_c`,
  `run_const_p`,
  the quadrature bed `PlugExact`) and the pymrm bed `Bed`; `test_model.py`
  checks them in seconds.
- `data/levenspiel-1972-printed-equations.csv`: the printed equations used,
  with the eq.-(24) defect carried as printed.
- `data/levenspiel-1972-printed-claims.csv`: the printed prose claims tested,
  quoted verbatim.
- `agreement.json`: the page's claims in format 2 (`docs/claims-design.md`),
  each registered once as a value, a bound or an exact result with how it is
  checked, and the break-table rows each claim must fail.

Runtime: about 11 minutes per run.

## Corrections

- 2026-08-09: stated that the bed is "the only device that is not exactly
  degenerate"; it is exactly degenerate too (side-by-side is parallel at
  $n = n' = d = 1$).
- 2026-10-29: stated the separability diagonal as an optimiser stall of 8.55e-6
  (batch) and 2.38e-5 (mixed flow), with nine entries where the multistart
  stopped more than 1e-6 short; those were artefacts of a one-sided
  finite-difference Jacobian, and the side-by-side diagonal is below 1e-9 on
  every device, with one such entry.
- 2026-10-29: stated three fit-only off-diagonal entries as 1.85e-5, 5.31e-5 and
  1.86e-5; they are 7.4e-6, 3.45e-5 and 1.39e-5.
- 2026-10-29: stated a $d = 1$ bias of 5.5e-7 in the Fig.-6 transform; it is
  below 1e-7.
- 2026-11-02: said the bed's Heun march reads an apparent time order of 3.16 at
  200 steps because its time error had fallen onto the 400-cell spatial floor.
  The cause was the read-off: at 25, 50 and 100 steps the 41 observation times
  are not all step times (at 100 steps 21 of the 41 are) and the conversion was interpolated between steps. With
  the space error cancelled the same ladder (400 cells, 25 to 200 steps) gives 3.28; on step counts
  whose grid holds every observation time the orders are 1.99 to 2.00.
- 2026-11-02: gave the slope of the pseudo-steady cost against $\varepsilon$ as
  1.009; the excess over 1 was the time error of the $\varepsilon = 0$
  reference (200 Heun steps). Against a reference of 1600 steps the slope is
  1.000; $\varepsilon^*$ is unchanged at 4.30e-3.
- 2026-11-02: said degeneracy 5 fails in the two well-mixed devices by 3e-2
  and 1e-1; it fails by 1.2e-1 (mixed flow) and 3.5e-1 (held $C_{\rm A}$).
- 2026-12-22: stated that a well-mixed fluid can never tell series from parallel
  decay. That holds for one run at one flow rate; two runs at different flow
  rates separate them.
- 2026-12-22: stated that no reactor separates more than one class pair at 0.2
  percentage points. That holds for one run at $\kappa = 1.5$, $\lambda = 3$; in
  a run twice as long the bed separates two.
- 2026-12-22: called the activity profile descending for parallel and ascending
  for series decay. It is the other way round; those words fit the coke deposit.
- 2026-12-22: stated that no experiment in a batch or a bed can distinguish
  side-by-side from parallel decay. No single run can; a second run with another
  poison content of the feed does. Another reactant content does so only together
  with a run at another flow rate.
- 2026-12-22: called the $\sigma = 0$ row the paper's own protocol for eq. (6)
  and said that the page confirms it. With $C_{\rm P}$ held and the poison
  consumed, the order read off $\tau'$ is $2 - 1/d$, not $d$; the activity must
  come from the reactor balance.
- 2026-12-22: called the remaining misfit the resolution an experiment must have
  to refute the wrong class. That holds for a systematic error; random errors
  average out over the readings.
- 2026-12-22: stated without exception that parallel, series and independent
  decay stay distinct in the batch. Parallel and independent coincide there at
  $\kappa = \lambda$.
- 2027-01-02: stated (also in the entry of 2026-12-22 on side-by-side decay, now
  corrected) that a second run with another reactant content of the feed separates
  side-by-side from parallel decay. Parallel decay with $n' = 0$ and refitted
  constants describes both runs; a run at another flow rate is needed as well.
- 2027-01-02: stated that a flat activity profile along the bed means independent
  decay. A poison in the feed in large excess gives a flat profile too.
- 2027-01-02: stated that the page solves all four of the paper's batch-solids
  contactings. It leaves out the recycle reactor; its fourth case is the mixed
  reactor with $C_{\rm A}$ held.
- 2027-01-02: called all five identity families unstated in the paper. The paper
  states the first one ($n' = 0$, p. 267).
