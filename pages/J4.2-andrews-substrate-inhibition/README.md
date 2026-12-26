# J4.2: Andrews' inhibition function

Substrate that feeds microorganisms can also inhibit their growth. **In Andrews'
model (1968) such inhibition only delays a batch culture, but it can make a
chemostat with a sterile feed wash out for good.** At his constants a batch
with 10 g/l of substrate takes 5.26 <!-- claim: batch_time_ratio_vs_no_inhibition --> times as long to grow from `0.005` to 5 g/l of biomass as without
inhibition: it grows slowly from the start, which on a linear plot looks like a lag. A
chemostat fed with 5 g/l of substrate has two stable states, operation and washout, at
residence times between 1.24 <!-- claim: theta_washout_h --> and 3.51 <!-- claim: theta_transcritical_h --> h. At his 3 h, a start-up from a reactor without
substrate needs 0.184 <!-- claim: critical_inoculum_g_per_l --> g/l of biomass at the start; with less it washes out.

The page tests the sentence of his Summary (p. 707):

> *"Simulation studies show that the primary result of inhibition by substrate
> in a batch culture is an increase in the lag time whereas in continuous
> culture inhibition by substrate may result in process instability."*

**The paper prints no table.** Every parameter set is typeset inside a figure
legend, and reading a typeset legend is transcription. **Nothing here is
digitised**, so the page does not establish empirical adequacy against Andrews'
plotted curves. Four things are read by eye *inside* figures and declared where
they are used: Fig. 7's typeset annotation, the hour at which the `K_i = 2` g/l
curve of Figs. 5 to 7 reaches the top of the plot, and the starting points of the
curves of Figs. 9 and 10. None of them enters a computation.

## What it finds

**The batch claim survives as a delay; how much of it is lag depends on the
definition.** Going from no inhibition to Andrews' `K_i` multiplies the time to
reach his target biomass by 5.2564 <!-- claim: batch_time_ratio_vs_no_inhibition -->.
By the tangent to `ln X` at the peak specific growth rate,
94.40 % <!-- claim: lag_share_of_delay_Ki2 --> of that increase is lag and
5.65 % <!-- claim: lag_expo_share_Ki2 --> a slower exponential phase; the lag share
is 87.78 % <!-- claim: lag_share_of_delay_Ki10 --> at `K_i = 10` g/l and
91.25 % <!-- claim: lag_share_of_delay_Ki5 --> at 5 g/l. By the tangent at the start
there is no lag at all: the culture grows from `t = 0`, at
0.1666 <!-- claim: batch_start_growth_rate_per_h --> 1/h, and stays within 10 % of
that rate for 75.9 % <!-- claim: batch_near_start_rate_fraction --> of the run.
Andrews gives no definition; his "lag" is the flat start of a linear plot of `X`
(Fig. 5).

**What the peak-rate split does not say.** The peak specific growth rate changes by only
-19.43 % <!-- claim: peak_growth_rate_drop_rel -->, but the run reaches its peak
at 99.904 % <!-- claim: peak_time_fraction --> of its duration and is above half
the peak rate for 1.7490 % <!-- claim: above_half_peak_fraction --> of it; the
rate the culture actually realises, `ln(X_f/X_i)/t_f`, changes by
-80.98 % <!-- claim: batch_realised_mean_growth_drop_rel -->. During the lag the
biomass rises 114.67 <!-- claim: lag_biomass_fold_rise -->-fold. And the share
is a partition only near Andrews' own target: the lag does not depend on the
target and the delay does, so at a target of 1 g/l the same decomposition
returns 109.4003 % <!-- claim: lag_share_of_delay_at_Xf1 -->.

**Both of his stated numerical results come back out of a closed form.**
Constant yield collapses eqs. (4)-(5) to one autonomous ODE with a rational
integrand, so partial fractions give the batch time exactly (both sympy
residuals zero):

```
t = (1/mu_hat) [ (S_f - S_i)/K_i + (K_s/a) ln(S_i/S_f)
                 + (1 + a/K_i + K_s/a) ln(X_f/X_i) ],    a = S_i + X_i/Y
```

It gives 36.527476 <!-- claim: batch_time_direct_h --> h against Andrews' "36 hr"
(+1.4652 % <!-- claim: batch_time_direct_vs_printed36_rel -->) and
12.371597 <!-- claim: batch_time_seeded_h --> h against his "12.5 hr"
(-1.0272 % <!-- claim: batch_time_seeded_vs_printed12p5_rel -->), and agrees
with LSODA to below 1e-9 <!-- claim: batch_closedform_vs_lsoda_rel --> while
sharing no code with it. The second depends on reading one sentence of p. 715,
which supports three literal readings (reset, increment, or a 2/4/6 ladder) with
a raw spread of 11.5442 % <!-- claim: seed_readings_raw_spread_rel -->. The
typeset annotation inside Fig. 7, *"`S_i` ADDED IN INCREMENTS OF 2.0 GM/L"*, is
the increment reading, so that is the one reported; the reset reading is
-0.0419 % <!-- claim: seed_reset_vs_increment_rel --> from it, and the ladder
reading is the one the annotation excludes.

**The continuous claim is proved rather than illustrated.** At Andrews' `θ` and
`S_0` there are three steady states:

| | `S_1` (g/l) | `X_1` (g/l) | positive or slow eigenvalue (1/h) | |
|---|---|---|---|---|
| lower | 0.0150567 <!-- claim: steady_S_lower_g_per_l --> | 2.492472 <!-- claim: steady_X_lower_g_per_l --> | fast: -73.019142 <!-- claim: lower_node_fast_eigenvalue_per_h --> | stable node |
| upper | 3.984943 <!-- claim: steady_S_upper_g_per_l --> | 0.507528 <!-- claim: steady_X_upper_g_per_l --> | +0.0561790 <!-- claim: saddle_positive_eigenvalue_per_h --> | saddle, eq. (9)'s root |
| washout | `S_0` | 0 | -0.0481080 <!-- claim: washout_eigenvalue_haldane_per_h --> | stable node |

The saddle's sign is not numerical luck: with `μ(S*) = 1/θ`,
`det J = μ'(S*) X_1/(Yθ)`, so `det J` carries the sign of `μ'` exactly. This is a
textbook argument: Rawlings & Ekerdt set it as Exercise 10.9 (pp. 615-616), with the
same Jacobian as a hint, and refer to Yano and Koga (*Biotechnol. Bioeng.* 11, 139,
1969), which was not consulted here. Washout is stable, so the reactor is bistable, which is what *"may result in process
instability"* means.

**Inhibition barely moves the steady state and completely changes its basin.**
At the same `mu_hat`, `K_s`, `θ` and `S_0`, dropping the inhibition term moves
the operating substrate by 0.3778 % <!-- claim: monod_vs_haldane_S_shift_rel -->
and the operating biomass by
-0.0011 % <!-- claim: monod_vs_haldane_X_shift_rel -->, and takes the washout
eigenvalue to +0.660702 <!-- claim: washout_eigenvalue_monod_per_h --> per hour,
from stable to unstable.

**There are two washout conditions and eq. (11) is only one of them.** Andrews'
`θ_w = 1/mu_hat_m` = 1.244949 <!-- claim: theta_washout_h --> h is the fold and
contains no `S_0`. The other, washout stable whenever `μ(S_0) < 1/θ`, i.e.
`θ < 1/μ(S_0)` = 3.506000 <!-- claim: theta_transcritical_h --> h, depends on
the feed and he does not print it. Between the two the chemostat is bistable if
`S_0 > S_m`, and Andrews operates there; for a more dilute feed only washout exists
between them.
Under Monod only the second condition survives.

**The six outcomes of his Figs. 8 to 10 reproduce**, and the page
root-finds the thresholds he does not print, on event-terminated integrations.
The critical inoculum is 0.1842466 <!-- claim: critical_inoculum_g_per_l --> g/l;
over the sampled `S_1(0)` Andrews never prints it varies
5.2120 % <!-- claim: critical_inoculum_S1_init_sensitivity_rel -->, and only
0.4071 % <!-- claim: critical_inoculum_S1_init_sensitivity_narrow_rel --> with
the largest sample left out. The critical step is `S_0` =
17.28760 <!-- claim: critical_step_S0_g_per_l --> g/l, and the critical ramp
duration is 0.8720668 <!-- claim: critical_ramp_duration_h --> h, so his 1 hr
ramp clears it by only 14.67 % <!-- claim: andrews_ramp_margin_rel -->. The
critical inoculum and the critical step are each computed twice, by routes that
share only the right-hand side (a root of the outcome, and the saddle's stable
manifold or a separatrix side test), agreeing to below
1e-9 <!-- claim: critical_inoculum_two_routes_rel --> and below
1e-9 <!-- claim: critical_step_two_routes_rel -->.

## Two extensions

**At Andrews' feed and residence time a small seed removes the instability.** He
defines `X_0` in eq. (7) and never gives it a value. A feed biomass of
0.0213935 <!-- claim: feed_seed_removing_hysteresis_g_per_l --> g/l,
0.8583 % <!-- claim: feed_seed_share_of_operating_biomass --> of the operating
concentration, removes the fold: there the low-growth state that has replaced
washout and the saddle merge. At `S_0` = 20 g/l, the end of his Fig. 10 step, it
takes 5.34 <!-- claim: feed_seed_at_S0_20_g_per_l --> g/l,
53 % <!-- claim: feed_seed_share_at_S0_20 -->.
The reported value is the double root `G = G' = 0`, which has no grid in it;
counting steady states on a scan is grid-limited, and on its finest scan it is
still 1.2e-9 <!-- claim: feed_seed_fold_two_routes_rel --> away.

**Plug flow with a seeded feed has one steady state, and at Andrews' residence time
it is the poorer reactor.** The steady balance is an initial-value problem along the
reactor, so with biomass in the feed the outlet is unique and its biomass increases
with residence time; with a sterile feed the outlet biomass is zero. At the same feed
(`S` 5 g/l, `X` 0.1 g/l) and 3 h the chemostat also has a single steady state, with
2.593 <!-- claim: chemostat_same_feed_X_g_per_l --> g/l of biomass against
0.239 <!-- claim: pfr_outlet_X_at_tau3_ncell800_g_per_l --> g/l for plug flow; at 2 h
the chemostat has 3 <!-- claim: chemostat_same_feed_states_at_2h --> steady states.
All substrate enters at the inlet. Andrews' proposal, *"multistage operation with
separate substrate supply to each reactor"*, is a different reactor and is not solved
here.

## What pymrm adds

Little to the 0-D physics: a pymrm backward-Euler marcher (`NumJac((1, 2))` +
`newton`) agrees with LSODA, and the batch closed form owes nothing to pymrm. What pymrm does add is the spatial
comparison: `construct_convflux_upwind` + `construct_div` + `NumJac` + `newton`,
with an `{"outflow": True}` outlet read through `compute_boundary_values`, solve
the plug-flow fermenter with a seeded feed. Both refinement studies give observed orders from
successive differences of at least 0.95 <!-- claim: pymrm_march_time_step_order -->
and at most 1.05 <!-- claim: pymrm_march_time_step_order --> for the marcher, and
of at least 0.95 <!-- claim: pfr_outlet_grid_order --> and at most
1.05 <!-- claim: pfr_outlet_grid_order --> for the plug-flow grid, and the reported plug-flow outlet at `τ = 6` h is the
Richardson value 0.6076461 <!-- claim: pfr_outlet_X_at_tau6_richardson_g_per_l -->
g/l rather than a single grid's value.

## Seven printed defects, reported and none repaired

- **eq. (9) is printed with a bare `+`, not `±`**; the root it returns is the
  **higher** one, which this same paper calls unstable. The page root-finds both
  and checks eq. (9) against the upper one.
- **eq. (10) is printed `X_i = Y(S_0 − S_1)`** where `X_1` is meant: `X_i` is
  this paper's symbol for the *initial inoculum* (p. 713, Fig. 9's key).
- **Figs. 4 and 7 print `Y = 0.5 GM/L`** for a yield the text defines as
  dimensionless.
- **`"Recherces"`** [sic] in reference 1; **`"step chances"`** [sic] on p. 719;
  **`"innoculum"`** throughout; **`"a inhibition function"`** [sic] in the Summary.

## An approximation that is *not* filed as a defect

Andrews defines `K_s` and `K_i` as the low and high substrate concentrations at
which `μ = mu_hat/2`. Solving eq. (1) for that gives
`S = K_i(1 ∓ sqrt(1 − 4K_s/K_i))/2`, so both definitions are exact only as
`K_s/K_i → 0` and **neither has a solution unless `K_i ≥ 4K_s`**, which is
exactly the condition under which his own eq. (2) gives `mu_hat_m ≥ mu_hat/2`.
At the `K_i` of his chemostat figures the exact roots are
0.0304640 <!-- claim: half_rate_low_root_g_per_l --> and
1.969536 <!-- claim: half_rate_high_root_g_per_l --> g/l,
+1.5468 % <!-- claim: Ks_definition_rel_error --> and
-1.5232 % <!-- claim: Ki_definition_rel_error --> off the values he names them
for. That is at `K_i` = 2 g/l; at his Fig. 4 (1 g/l) it is
+3.1947 % <!-- claim: Ks_definition_rel_error_Ki1 --> and
-3.0958 % <!-- claim: Ki_definition_rel_error_Ki1 -->, at his Fig. 1 (0.5 g/l)
+6.8502 % <!-- claim: Ks_definition_rel_error_Ki0p5 --> and
-6.4110 % <!-- claim: Ki_definition_rel_error_Ki0p5 -->.

## What J4.1 left here

`pages/J4.1-monod/` transcribed **Froment eq. (1.5.2-4)** and **Rawlings &
Ekerdt's `mu_m S/(K_s + S + K_1 S^2)`** and left them to J4.2. This page loads
that CSV and proves in sympy that both are Andrews' eq. (1), with Froment's `r_m` =
Andrews' `mu_hat` and Rawlings' `K_1` = `1/K_i`.

It also finds a trap in the crossing. J4.1's `froment_rm_definition` row records
Froment defining `r_m` as *"the maximum specific rate of biomass growth"*, true
for his Monod eq. (1.5.2-1) and **false** for his inhibition eq. (1.5.2-4), where
the maximum is `r_m/(1 + 2 sqrt(K_S/K_i))`. At Andrews' constants, carrying that
definition across overstates the maximum by
24.4949 % <!-- claim: rm_as_maximum_overstatement_rel -->.

## Corrections

- 2026-11-19: the notebook said a non-zero-gradient outflow condition is "which is where the extra order would appear". No extra order appears on this first-order upwind scheme: under `{"outflow": True}` the outlet read converges with observed orders from successive differences of at least 0.95 <!-- claim: pfr_outlet_grid_order --> and at most 1.05 <!-- claim: pfr_outlet_grid_order -->.

- 2026-12-23: said that inhibition in a batch culture "shows up as lag, not as a slower exponential phase". That holds for one definition of lag, the tangent at the peak rate; the culture grows from the start, within 10 % of its initial rate for 75.9 % <!-- claim: batch_near_start_rate_fraction --> of the run.
- 2026-12-23: said that the plug-flow reactor and the chemostat "differ only in their" mixing. The plug-flow feed was seeded and the chemostat feed sterile; with the same seeded feed the chemostat does not wash out at 3 h and holds 2.593 <!-- claim: chemostat_same_feed_X_g_per_l --> g/l of biomass.
- 2026-12-23: said that plug flow is the infinite-stage limit of Andrews' multistage proposal and confirms his prediction in that limit. His proposal has a separate substrate supply to each reactor; the plug-flow fermenter takes all substrate at the inlet and tests nothing about it.
- 2026-12-23: said that a small feed biomass removes the hysteresis entirely, because washout stops being a steady state. The seed is small only near Andrews' feed (at 20 g/l it is 53 % <!-- claim: feed_seed_share_at_S0_20 --> of the operating biomass), and the hysteresis ends where the low-growth state and the saddle merge.
- 2026-12-23: said that eq. (1) is 0/0 at `S = 0` and that every batch run begins there. Its limit there is 0, it only divides by `S`, and the batch runs start at 10 or 2 g/l; the start-up run of Fig. 9 begins at `S = 0`.
- 2026-12-23: said that the second washout condition produces bistability, without its condition. It does so only if `S_0 > S_m`. For a more dilute feed `model.steady_states` returned a state above the feed, with negative biomass; it now returns none.
- 2026-12-23: quoted p. 719 as saying that the step from 5 to 20 g/l ends in "process failure". Those words stand there in a sentence on shorter residence times; that the step fails is read from Fig. 10.
- 2026-12-26: advised "A steady state that barely moves can still change character completely". At `3` h and `5` g/l of feed the operating state stays a stable node with and without inhibition; the washout state, which lies at the same place in both, turns from unstable to stable.
- 2026-12-26: advised "compute the important ones a second way, as `model.fate` and `model.separatrix_X_at` do here" without saying that `model.fate` stops at its integration limit `tend` and returns a run that is still recovering as washout. At a residence time just below `3.51` h, where runs are slow, the default gives a critical inoculum that is too high (section 6 prints one case beside the stable-manifold value); `model.fate` now warns when a run ends at `tend` without an outcome.
- 2026-12-26: advised "state the definition and the target biomass with any lag you quote". The lag by the peak tangent does not depend on the target biomass; it depends on the inoculum and the initial substrate. Only the lag share depends on the target.
- 2026-12-26: advised "fit $\hat\mu$, $K_s$, $K_i$" without saying which rates. Rates measured only above `S_m` leave `K_s` and `S_m` poorly determined, rates measured only below it `K_i` and `S_m`.
- 2026-12-26: the description said that inhibition "delays the batch 5.26-fold". The batch takes 5.26 <!-- claim: batch_time_ratio_vs_no_inhibition --> times as long to grow from `0.005` to `5` g/l of biomass; the delay is that time minus the time without inhibition.

## Sources

**Origin, on disk and read in full**: Andrews, J. F., *A Mathematical Model for
the Continuous Culture of Microorganisms Utilizing Inhibitory Substrates*,
**Biotechnol. Bioeng. 10**(6), 707-723 (1968), doi `10.1002/bit.260100602`.
Every page was read on a render at
the file's native resolution. **The text
layer was used only for searching**: it turns `X_1` into `XI`, which is the
failure that would have hidden eq. (10)'s defect.

**Cited by Andrews, not consulted**: Haldane (1930), the origin of
the inhibition function itself; Dixon & Webb (1964), his source for fitting it;
Monod (1942); Moser (1958); Teissier (1936); Contois (1959); Koga & Humphrey
(1967); Brennan's PACTOLUS report (1964). Nothing is attributed to any of them
beyond what Andrews prints.

**Borrowed**: `pages/J4.1-monod/data/printed-growth-laws.csv`, six rows.
Everything from Froment, Rawlings & Ekerdt and Levenspiel arrives through J4.1's
transcription, except Rawlings & Ekerdt's Exercise 10.9 (*Chemical Reactor Analysis
and Design Fundamentals*, 2nd ed., pp. 615-616), read for this page.

## Files

| file | what it is |
|---|---|
| `index.py` / `index.ipynb` | the page (jupytext pair) |
| `model.py` | growth laws, batch closed form, chemostat states and classifier, and the two pymrm models |
| `test_model.py` | fast checks of `model.py` |
| `data/andrews1968-printed-model.csv` | every equation, figure-legend parameter set, in-figure annotation and claim used, verbatim, with flags |
| `agreement.json` | the claims, written by the last code cell |

## Validation summary

- the paper's own identities, all exactly zero in sympy, and the batch-time partial
  fraction and its antiderivative;
- two stated batch times and the six outcomes of Figs. 8 to 10 reproduced:
  **reproduction, not validation**, since they are Andrews' own PACTOLUS output. His
  curve itself reaches 5 g/l at about 36 h, so most of the difference from the closed
  form is in the curve; its cause is not established;
- four quantities computed twice by independent routes, and two transcription
  checks labelled as such;
- both error-carrying axes refined, and a break table in which every non-structural
  claim has a row that fails it.

## Reuse

Read `K_s` and `K_i` as the constants of eq. (1), not as the half-rate
concentrations they are named for. Do not carry a Monod textbook's definition of
`r_m` across to the inhibition form. Compute with eq. (6)'s form, not eq. (1)'s:
they are the same function but eq. (1) divides by `S`, and the start-up run of
Fig. 9 begins at `S = 0`. Check **both** washout conditions, not just the printed
one, and `S_0 > S_m`. Compute the feed seed that removes the hysteresis for your own
feed (`model.fold_point`). State the definition, the inoculum and the initial substrate
with any lag you quote, and the target biomass with any lag share. Root-find your
thresholds: a coarse sweep would hide how narrowly Andrews' ramp clears the critical
one. Double the integration limit `tend` of `model.fate` until they no longer change;
it warns when a run ends there without an outcome.
