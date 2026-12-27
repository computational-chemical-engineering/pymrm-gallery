# J4.1 - Monod

**A batch growth curve can show that the growth rate stops rising in proportion to the
food, but one run may not show which law it follows.** Microbes grow faster when they have more food (the
substrate). In Monod's equation the rate rises to a maximum; its constants are that
maximum and the substrate concentration at which the rate is half of it. On the one run
used here, seven intervals printed by Levenspiel, Monod's law and four alternatives
all fit with a root-mean-square misfit below 0.04<!-- claim: rmsB_max_five_laws --> h⁻¹, for growth rates up to
0.78<!-- claim: mu_max_interval --> h⁻¹, when each law is averaged over the interval. In this run Contois's law and
Monod's are even the same curve; a second run with much less substrate can separate
them. Evaluating the laws at the printed average substrate instead makes Monod's
misfit 1.7<!-- claim: routeA_over_routeB_monod_rms --> times larger and changes the ranking, partly through one doubtful printed
value.

The rate law is read from section 1.5.2 of Froment, De Wilde & Bischoff, eq.
(1.5.2-1), and the list of five laws from Rawlings & Ekerdt p. 596, who call Monod's
*"the simplest form of the Langmuir adsorption isotherm"*. **Monod's 1949 paper was not
consulted**: it is not on disk, and what this page says about Monod is what these books
print about him.

## What it finds

**One of the four alternatives, Contois's law, cannot be separated from Monod's by one
constant-yield batch run, and this is exact.** Constant yield makes the biomass an affine
function of the substrate, `X = φ(a − S)`, with `a = S0 + X0/φ` the total substrate of the
run, so

```
μ_m S/(K_sx X + S)  =  (μ_m/β) S / (K_sx φ a/β + S),     β = 1 − K_sx φ
```

which for `K_sx φ < 1` is Monod with `μ_m' = μ_m/β`, `K_S' = K_sx φ a/β`. Contois (1959,
p. 47) printed this map for continuous cultures, with the feed concentration in place of
`a`, and found Monod's constant proportional to the feed. On p. 48 he noted that over a
batch growth cycle at a fixed starting nutrient his relation reduces to Monod's. This page
applies the map to a batch fit, with the inoculum counted in `a`. The sympy
residual is exactly zero, and two fits of the two laws land on the same curve, with both
constants agreeing to better than 1×10⁻³ and the residual RMS to less than 1×10⁻¹⁰ h⁻¹.

**A second batch run with less substrate does separate them**, because `K_S'` is
proportional to `a`. With the fitted Contois law as the truth, a run that starts with
`S0 = 20` and `X0 = 1` has an apparent `K_S'` of 2.40<!-- claim: run2_KS_apparent --> instead of
20.45<!-- claim: routeB_monod_K_S -->, and it starts growing at 0.79<!-- claim: run2_early_mu_contois --> h⁻¹ where Monod's law
gives 0.44<!-- claim: run2_early_mu_monod --> h⁻¹. The χ² test of one Monod curve through both
runs has a noncentrality of 61.6<!-- claim: run2_chi2 --> against a 95 % limit of 21.0<!-- claim: run2_chi2_limit -->, so it nearly always
rejects at the scatter of this table. With about half the total substrate (`S0 = 100`, `X0 = 1`)
the power is 0.76<!-- claim: run2_half_substrate_power -->, and with nearly the same starting substrate (`S0 = 148`, `X0 = 0.5`) only 0.13<!-- claim: run2_similar_power -->.

**Moser contains Monod at `n = 1`**, so no data can reject Moser in favour of Monod, but
data can reject Monod when `n` is well above 1. With a Moser law of `n = 3` as the
truth, with the maximum rate and half-rate substrate of the fitted Monod law, the closest Monod curve on these seven intervals is 1.62<!-- claim: sep_moser_n3_over_scatter --> times the scatter
away.

**About one run gives an even chance of rejecting Blackman; Tessier needs six to nine.**
This is for a χ² test of one law against the averages of the repeats, 7 intervals minus
2 constants. The number of repeats `N*` at which the expected excess sum of squares equals the 95 %
limit is 1.30<!-- claim: Nstar_blackman --> for Blackman and 10.3<!-- claim: Nstar_tessier --> for Tessier. It is a scale, not a sample
size: at `N*` the χ² test rejects with power 0.73<!-- claim: power_at_Nstar -->. One run already gives
0.59<!-- claim: power_one_run_blackman --> for Blackman and 0.10<!-- claim: power_one_run_tessier --> for Tessier. An even chance takes 0.82<!-- claim: Nhalf_blackman --> to
1.15<!-- claim: Nhalf_blackman_dof --> runs for Blackman and 6.5<!-- claim: Nhalf_tessier --> to 9.1<!-- claim: Nhalf_tessier_dof --> for Tessier, depending on whether
the scatter is taken over 7 intervals or 5 degrees of freedom.

**Monod and Blackman agree exactly on both of the properties Froment defines the
constants by.** Blackman reaches `μ_m`, and at `S = K_S` - which sits on its
*linear* branch - it gives exactly `μ_m/2`. The two part company at the branch
switch, where the gap is **exactly `μ_m/3`**; on the lower branch the largest gap
is `μ_m(3−2√2)/2 = 0.0858 μ_m`<!-- claim: sym_blackman_gap_lower_over_mum --> at `S = (√2−1)K_S`. Both closed forms are checked
against a root-found extremum.

**On the one batch run used here, the ranking of the five laws depends on the data
reduction and on one doubtful cell.** Levenspiel's Problem 29.18 prints seven intervals and
asks only to *"Fit the Monod equation to this data"*. The printed averages suggest a
shortcut, route A: compare `μ_i = ln(C_C^end/C_C^start)/Δt` with `μ(C̄_A)`. Monod is then
**last** of the four two-parameter laws (RMS 0.05469<!-- claim: rmsA_Monod --> h⁻¹ against Blackman's
0.02677<!-- claim: rmsA_Blackman -->) and Moser's exponent comes out n = 1.93<!-- claim: routeA_n_moser -->, which passes the 95 % F test
at F = 12.27<!-- claim: routeA_F_moser_vs_monod --> against F(1,4) = 7.71<!-- claim: F_crit_95 -->. Both results lean on the printed cell this
page flags. With that cell at its balance-implied 60.18<!-- claim: balance_row4_imputed_CA -->, F is 5.45<!-- claim: routeA_F_imputed -->, below the
limit, and Tessier is the best of the four (0.0357<!-- claim: rmsA_imputed_Tessier --> against Blackman's 0.0406<!-- claim: rmsA_imputed_Blackman --> and
Monod's 0.0469<!-- claim: rmsA_imputed_Monod -->).

Route B averages each law exactly over the interval, with the substrate taken from the
table's own material balance and no new parameter. For Monod this is Levenspiel's integrated
batch equation (his eq. 3, p. 631), and he calls the integrated method *"probably better,
all round"* (p. 633). Tessier is best here too. What the exact average changes is Blackman's
place, from second to last. Monod's residual falls by 42 %<!-- claim: routeB_monod_rms_drop -->, from 0.0547<!-- claim: rmsA_Monod --> to
0.0315<!-- claim: rmsB_Monod --> h⁻¹: replacing the flagged cell alone gives 0.0469<!-- claim: rmsA_imputed_Monod -->, and the exact average gives
the rest. The exponent drops to 1.51<!-- claim: routeB_n_moser --> and F to 1.44<!-- claim: routeB_F_moser_vs_monod -->.

**A seeded bootstrap prices that, with a control, and every draw is refitted
the way route A fits the real data.** On data the Monod model itself generates,
route A's nominal-5 % F test rejects Monod **36.5 %<!-- claim: boot_size_forward_truth --> ± 1.1 %<!-- claim: boot_size_forward_se -->** of the time and
puts the median exponent at **1.61<!-- claim: boot_median_n_forward_truth --> ± 0.0074<!-- claim: boot_median_n_forward_se -->**. Run the identical test on data drawn from route A's
*own* model - where it is correctly specified - and it sits **at its nominal
size, 4.95 %<!-- claim: boot_size_control_truth --> ± 0.5 %<!-- claim: boot_size_control_se -->**, returning a median exponent of **1.01<!-- claim: boot_median_n_control_truth --> ± 0.0049<!-- claim: boot_median_n_control_se -->**. So the
small-sample F approximation at n = 7 is essentially exact and is not the
culprit; the whole of the distortion is the reduction. The observed F = 12.27<!-- claim: routeA_F_moser_vs_monod --> has
**p = 0.23<!-- claim: boot_p_of_observed_F --> ± 0.0094<!-- claim: boot_p_of_observed_F_se -->** against a properly generated Monod null. Those six numbers
are Monte-Carlo estimates over 2000 seeded draws - **four frequencies and two
medians**, not six frequencies - and the page prints the sampling error beside
each: binomial for the frequencies, from the order statistics for the medians. At
that draw count the four frequencies are seed-independent in their **leading
figure only** and the two medians to at least **two** figures; the four-figure values on
the page are exact for the seed and reproducible, not resolved.

Reading each draw's fit off the scan grid instead of refining it, while
comparing the result against a *refined* observed F, gets those six numbers
wrong, and it is a **break row**. An unrefined Moser
fit cannot reach its own optimum, so it deflates F on every draw - grid-only, the
control reads a **conservative-looking 2.1 %<!-- claim: boot_gridonly_size_control -->** and a median exponent of 0.95<!-- claim: boot_gridonly_median_n_control -->. A
grid-limited extremum is invisible to every perturbation test, so the page prints
the refinement's convergence instead - as the count of draws whose two-dimensional
fit still ends above the one-dimensional fit nested inside it, taken from the grid
start alone, because the shipped fit's second start sits exactly on the nesting
point and makes that count zero at every refined depth by construction (the grid-only row has no pair of starts at all). The page prints
both counts and says which of them is a measurement. The conclusion: a
control **at** nominal size exonerates the F approximation better than a
conservative one does. One convention worth stating with it - the forward size is
a bias-to-noise ratio and reads 0.3655<!-- claim: boot_size_forward_truth --> ± 0.0108<!-- claim: boot_size_forward_se --> at route B's residual scatter
against 0.2355<!-- claim: boot_size_forward_at_routeA_sigma --> ± 0.0095<!-- claim: boot_size_forward_at_routeA_sigma_se --> at route A's, while the control's size is scale-free
(0.0495<!-- claim: boot_size_control_truth --> ± 0.0049<!-- claim: boot_size_control_se --> and 0.0470<!-- claim: boot_size_control_at_routeA_sigma --> ± 0.0047<!-- claim: boot_size_control_at_routeA_sigma_se -->),
which is exactly what a correctly specified test should do.

**The reduction bias is larger than the signal it is judged against.** At
`C̄_A = 9` the shortcut misstates the rate by **0.0663<!-- claim: bias_max_abs_excl_bad_row --> h⁻¹**, which is **1.21<!-- claim: bias_over_routeA_rms -->×**
the residual scatter that route A ranks the five laws on. It has a sign: Monod's `μ` is
concave, so `μ(mean) > mean of μ`, most of all near exhaustion, and a Moser law fitted this
way gets an exponent that is too large. The last interval consumes **1.89<!-- claim: max_swing_over_CAbar --> times** its own
printed average substrate concentration.

**A chemostat separates Contois from Monod as well**, when it is run at two or more *feed*
concentrations. Contois (1959, p. 46) made that comparison and found the critical dilution
rate independent of the feed; see `J4.3`. Monod washes out at `D_c = μ_m S_f/(K_S+S_f)`;
Contois at `D_c = μ_m` whatever the feed. The two cross at **exactly `S_f = a`**,
the substrate intercept of the batch run's own material balance (root-found
at 197.1<!-- claim: Sf_crossing -->, equal to the balance's 197.120<!-- claim: balance_a --> to within the Contois fit's exit
tolerance, below 1×10⁻³ relative), and separate on either side: the gap
exceeds one tenth below `S_f = 95.5`<!-- claim: Sf_for_10pct_gap --> and reaches a factor **1.83<!-- claim: Dc_ratio_at_Sf20 -->** at `S_f = 20`.

## One printed cell, reported and not repaired

All three books assume a constant yield, which forces `C̄_A` to be an affine
function of the interval-average biomass - a check needing no kinetics at all.
**Six of the seven rows sit on that line at R² = 0.99996<!-- claim: balance_R2_six_rows -->; all seven give
0.98505<!-- claim: balance_R2_all_rows -->.** Route A reads all seven printed `C̄_A` directly; route B never reads
that column at all, and the `φ` and `a` it does use come from the **six-row**
line, the one that leaves row 4 out - so the datum route A leans on hardest is
the one route B's balance line drops, and a break row prices that by refitting
route B on the all-seven line.

A leave-one-out sweep says *which* row: dropping row 4 gives 0.99996<!-- claim: balance_R2_six_rows -->,
dropping any other leaves R² in [0.9757<!-- claim: balance_R2_loo_min_other -->, 0.9848<!-- claim: balance_R2_loo_max_other -->]. The six-row line predicts
`C̄_A = 60.18` for row 4 against the printed **43** - a residual of -17.18<!-- claim: balance_row4_residual --> where
the largest of the other six is 0.65<!-- claim: balance_worst_other_residual -->.

A candidate explanation is recorded **as an inference and then refused as a
systematic**: 43 is within 3.1 %<!-- claim: row4_end_of_interval_relgap --> of that interval's *end*-of-interval substrate
concentration (44.33<!-- claim: eoi_row4 -->), but applying the same substitution to rows 3 and 5 misses
their printed values by 16.8 %<!-- claim: eoi_row3_relgap --> and 53.6 %<!-- claim: eoi_row5_relgap --> (74.89<!-- claim: eoi_row3 --> against a printed 90, and 13.46<!-- claim: eoi_row5 -->
against 29). **Nothing is edited in the CSV**, and break rows show exactly what
the cell costs: put it back into the balance line, or propagate its
balance-implied value through every route-A fit **and through route A's F test**,
where it takes F from 12.27<!-- claim: routeA_F_moser_vs_monod --> to 5.45<!-- claim: routeA_F_imputed --> and flips the verdict.

## A defect that is not one

Rawlings' Tessier row prints `μ = μ_m(1 − e^{−K_s S})`, in which `K_s` must be a
*reciprocal* concentration - unlike the Monod and Blackman rows. That looks like
a misprint for the commoner `exp(−S/K_s)` until the Moser row is read, where
`K_s` adds to `S^n` and so carries units of concentration^n. The book is reusing
`K_s` as a model-local symbol, and the Moser row settles it. All three
`pdftotext` modes and the 300 ppi render agree on the printed exponent. Not
repaired, and not reported as a defect.

## Sources

**Read from (the E1.1 target)** - Froment, G. F., De Wilde, J. & Bischoff, K. B.,
*Chemical Reactor Analysis and Design*, 3rd edn, Wiley (2011), ISBN
978-0-470-56541-4, section 1.5.2, book pp. 26-29 (PDF 68-71), eqs. (1.5.2-1) to
(1.5.2-3), with the chapter reference list on book p. 58. The filename says
"Froment_Bischoff"; this is the **third** edition and De Wilde is a full author.
Equations were read on 300 ppi page images.

**Origin, cited and NOT consulted** - Monod, J., *Annu. Rev. Microbiol.* **3**,
371-394 (1949). Not on disk, not read.

**Model catalogue** - Rawlings, J. B. & Ekerdt, J. G., *Chemical Reactor Analysis
and Design Fundamentals*, 2nd edn (2025 printing), book p. 596 for the five
growth laws and the Langmuir remark, p. 595 for the one sentence that cites all
five, pp. 596-597 for the chemostat balances
eq. (10.18) and steady states eq. (10.19). Its reference [12] is the same 1949
paper. **Its five growth laws are cited to Bailey & Ollis and Shuler & Kargi**,
and nothing here is attributed to Blackman, Tessier or Moser personally.

**Feed comparison and batch remark** - Contois, D. E., *J. Gen. Microbiol.* **21**,
40-50 (1959), pp. 46 to 48; the case of `J4.3`.

**Data** - Levenspiel, O., *Chemical Reaction Engineering*, 3rd edn (1999),
Problem 29.18, book p. 644, read on a 600 ppi native render. Levenspiel
attributes the table to **"Monod, 1958, p. 74"** - the second edition of
*Recherches sur la Croissance des Cultures Bacteriennes* - **not** to the 1949
paper. That book is not on disk either and was not consulted. Which document
prints this table is not established here. **The table carries no units** for
either concentration column, and its `C̄_A` header carries an **overbar** that
every `pdftotext` mode drops.

## Files

| file | what it is |
|---|---|
| `index.ipynb` | the page; nine sections, executed clean, about 160 s |
| `index.py` | the edited source, paired with `index.ipynb` by jupytext |
| `model.py` | growth laws, `BatchMarch`, `PlugFlowFermenter`, `Chemostat` |
| `test_model.py` | fast checks of `model.py` |
| `data/levenspiel-p644-monod-batch.csv` | the seven printed intervals, with a sidecar that leads on the provenance chain and the flagged row |
| `data/printed-growth-laws.csv` | 30 equations and prose claims from the three books, verbatim, flagged and not repaired |
| `agreement.json` | every claim in format 2, each a value, a bound or an exact result and checked by its kind on every run; the notebook prints the counts |

## Validation summary

- **five symbolic identities**, all with sympy residual exactly zero: Monod ≡
  Langmuir; Monod's asymptote and half-rate point; Blackman sharing *both*;
  Moser ≡ Monod at n = 1; Contois ≡ Monod under a constant yield. Plus a
  *positive* statement that Tessier admits no such reduction;
- **a stated numerical result reproduced**: Rawlings' eq. (10.19) at their
  printed parameter set, to below 1×10⁻⁹ at three dilution rates, with
  their **printed formula** `D_c = μ_m S_f/(K_s+S_f)` - which evaluates to 5/6 = 0.8333<!-- claim: rawlings_Dc_closed_form --> at
  their own printed parameter set, an evaluation of theirs by this page and not a
  number they print - recovered to 0.00021<!-- claim: rawlings_Dc_relerr --> from a marched model - and break rows that
  change their printed `K_s` and `y` and watch the reproduction fail;
- **a second, independent computation of the headline fit**: route B's Monod
  constants re-derived through a pymrm backward-Euler marcher
  (`NumJac((1,2))` + `newton`, observed order 1.00 <!-- claim: pymrm_batch_observed_order --> from successive differences, Richardson extrapolated) that
  carries `S` as an unknown rather than substituting the yield - agreeing with
  LSODA to below **1×10⁻⁴** in both constants (the gap is set by the two fits'
  stopping rules, so it is quoted as that bound), with `S + X/φ` closing at round-off,
  below 1×10⁻¹³ (a tautology of the scheme, so it is quoted as a bound);
- **an exact identity for the spatial solve**: the pymrm plug-flow outlet equals
  the batch at `t = τ` (Levenspiel's Fig. 29.1 caption), observed order 1.00 <!-- claim: pfr_observed_order --> from successive
  differences, Richardson value within 1e-4 <!-- claim: pfr_richardson_relerr -->;
- **a defect-injection table**: every row is declared before it runs and recorded
  against the claims it targets, every non-structural claim has a row that fails
  that claim's own check, and the notebook prints the rows, the claims each one
  breaks and the counts. The quantities the page *proves* are exactly zero
  (identities, exact arithmetic, optimiser and root-find exits) are each
  registered as a **bound** with a stated basis and a limit that holds on any
  machine, so the set of claims does not depend on where a round-off number
  lands;
- **the plug-flow solve against the batch state** at the finest grid of its
  ladder, 6400 cells, where the outlet from `compute_boundary_values` (an
  `{"outflow": True}` outlet) is 0.000305<!-- claim: pfr_batch_relerr_finest --> relative from the
  initial-value solution, first-order upwind error that the observed order and the
  Richardson value above account for;
- **every number in this file, `meta.yaml` and the `models.yaml` entry** carries a
  claim marker checked against `agreement.json`, and every number the notebook's
  Markdown quotes is checked against its claim by `claims.says`;
- **the bootstrap's grid edge**: a draw whose scan optimum sits on an end of the
  search grid is refined from its grid winner as far as the zoom reaches past that
  end and kept in every bootstrap statistic. The upper ends are the limits `n → ∞`
  (a step) and `K → ∞`, which no finite grid contains, so such a draw's F is a lower
  bound and it moves a frequency by at most its own count. The page counts them as claims; at the noise of the six numbers above they
  are at most a few in 4000 (a fraction of at most 0.0025<!-- claim: boot_edge_fraction_main -->), at route A's larger
  scatter 0.93 %<!-- claim: boot_edge_fraction_routeA_sigma --> of the draws.

## Reuse

Integrate the growth law across each interval; do not evaluate it at the
interval-average substrate concentration. Before comparing growth laws, ask
whether your experiment can separate them: one constant-yield batch run cannot
separate Contois from Monod, and it can only test Moser's exponent. To separate
Contois, change the total substrate: a second batch run with little substrate and a
small inoculum, fitted together with the first, or a chemostat at two or more feed
concentrations. And check any printed batch table against
its own constant-yield material balance first; it is free, and it is sharp.

## Corrections

- 2026-12-27: said that a batch growth curve shows that growth saturates. The run excludes growth in proportion
  to the substrate, but it does not show a maximum rate: `mu = k ln(1 + S/S1)`, which has none, fits with a misfit of
  0.0381<!-- claim: rmsB_log_law --> h⁻¹.
- 2026-12-27: said that Williams' structured model is case J4.9. That case is ADM1 anaerobic digestion;
  Williams' model is not in the catalogue.
- 2026-12-27: said that a chemostat separates Contois from Monod. A chemostat alone does so with two or
  more feed concentrations; together with the batch run, one feed well below its total substrate is enough.
- 2026-12-27: the advice on `fit_B` did not name the limits of its search. Outside them Blackman's fit can return a
  wrong curve without an error.
- 2026-12-27: gave the distance between Moser (`n = 3`) and Monod without its condition, the maximum rate and the
  half-rate substrate of the fitted Monod law.
- 2026-12-27: the advice on a dispersed tubular reactor did not say that newton, started from the feed, can end on
  negative biomass.
- 2026-12-23: said that no batch experiment separates Contois from Monod and that a
  chemostat is the experiment to run. That holds for one run. Two batch runs can
  separate them when their total substrates differ enough.
- 2026-12-23: said that Moser cannot be separated from Monod by any constant-yield batch
  run, and that Tessier is the one alternative such a run could settle. No data can reject
  Moser in favour of Monod, but a run can reject Monod when Moser's `n` is well above 1,
  and Blackman is easier to settle than Tessier.
- 2026-12-23: said that `N*` is a half-power point and that one run is not enough for
  Blackman. The power at `N*` is 0.73<!-- claim: power_at_Nstar -->, and one run rejects Blackman with power
  0.59<!-- claim: power_one_run_blackman -->.
- 2026-12-23: said that replacing the flagged cell changes only which law comes last on
  route A. It also changes the best law, from Blackman to Tessier.
- 2026-12-23: called the chemostat feed comparison an experiment nobody ran. Contois (1959)
  ran it with another organism.
- 2026-12-23: said that the exercise instructs the reader to use the printed average
  substrate. It says only to fit the Monod equation, and of its two methods for batch data
  the book prefers the integrated equation.
- 2026-12-23: said that the source of the pymrm fermenter transplants unchanged into a
  pellet. It expects both substrate and biomass.
