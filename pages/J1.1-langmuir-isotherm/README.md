# J1.1: Langmuir 1918: the monolayer isotherm, and a multilayer equation that coincides with it at his pressures

**At the pressures of Langmuir's 1918 isotherms, his monolayer equation and his
own multilayer equation coincide, because with the second layer held as in the
liquid both describe a single layer.** The multilayer equation then puts at most
about 0.15 <!-- claim: share_above_first_max_pct --> % of the molecules above the first layer, and in the most sensitive isotherm the RMS
scatter of the data is 12.2 <!-- claim: scatter_over_sep_min --> times the largest separation of the two curves, so the isotherm
cannot choose between them. For carbon dioxide at 155 K the stable phase is the
solid; with the second layer held as in the solid the scatter is only about 1.8 <!-- claim: scatter_over_sep_min_solid --> times
the largest separation, so the margin is small. Langmuir does not use it for that; he argues from the
amounts, which stay below one monomolecular layer: the largest fitted saturation
amount is 0.857 <!-- claim: beta_max --> of a layer of cubes with the volume per molecule of the liquid.
The data do separate his isotherm from Freundlich's power law: with two refitted
constants each, Freundlich's RMS error is 3.82 <!-- claim: t7_F_over_L --> times Langmuir's for nitrogen on
mica at 90 K (Table VII), and it is the larger one on 13 <!-- claim: disc_n_langmuir_wins --> of the 14 isotherms with
at least four points.

Langmuir obtained his two constants by drawing a straight line as nearly as possible
through the points of the $p/q$-versus-$p$ plot. So most $q_\mathrm{cal}$ columns
are a two-parameter fit (three constants in Tables XIII and XVI, four in the last
columns of Table IX) compared with the data it was fitted to. That is a goodness of
fit. It is labelled one everywhere on this page and never reported as an agreement
metric.

**Pressures are in Langmuir's bars.** One bar in this paper is one dyne per sq. cm.,
a millionth of the modern bar (journal page 1365). Read as a
constant per modern bar, his printed $a$ would be wrong by that factor.

**Source.** Langmuir, I. (1918). *The Adsorption of Gases on Plane Surfaces of
Glass, Mica and Platinum*. J. Am. Chem. Soc. **40**(9), 1361–1403,
[doi:10.1021/ja02242a004](https://doi.org/10.1021/ja02242a004). Received June 25,
1918. **It is the only document read for the model and the data.** Identity confirmed from its
own title page on a native-resolution render: the contribution line
"[Contribution from the Research Laboratory of the General Electric Co.]", the
title, the by-line "By Irving Langmuir", "Received June 25, 1918", and the ACS
download stamp `jacsat/article-pdf/40/9/1361/` printed down the margin of every
page. **PDF page 1 opens with the numbered summary of the preceding article** on
the absorption spectra of metals in liquid ammonia; Langmuir's title sits below
it on the same page.

`pdfimages -list` reports every page as **CCITT-G4 bilevel at 300 ppi native**,
so pages were rendered at 300 ppi and every numeric cropped and re-read at digit
scale. **The text layer was not used for any digit**, and that discipline was
load-bearing: it renders eq. (37)'s coefficient as `25.2e16` where the
page prints `25.2e15`, a factor ten in every surface coverage
on the page, which would put **17 <!-- claim: beta_n_above_one_textlayer --> of 20** entries above the monolayer bound and
reverse the paper's conclusion. (The notebook counts it from the data.) It also mangled half the $b$ column of Table X.
One digit (Table VI, $p$ = `4.6?`) is a 5 on the image, and the arithmetic agrees:
with the printed constants only `4.65` gives the printed $q_\mathrm{cal}$ = `5.45`.

- `index.py`: the page source (jupytext percent format), paired with `index.ipynb`.
- `index.ipynb`: the page.
- `model.py`: the isotherm forms, the fits, the march of eq. (14) and the helpers the
  page calls; `test_model.py` checks them offline in seconds.
- `data/langmuir-1918-isotherms.csv`, every $(p, q_\mathrm{obs}, q_\mathrm{cal})$ of Tables II–XI and XIII–XVII, both bulbs.
- `data/langmuir-1918-constants.csv`, the fitted $a$, $b$ per table joined to the derived columns of Tables XVIII–XX.
- `data/langmuir-1918-lives.csv`, Tables XXI and XXII.
- `data/langmuir-1918-platinum-N0.csv`, Table XXV.
- `data/langmuir-1918-printed-claims.csv`, the 36 scalars living in prose, equations or table headers.

**No other page's dataset is loaded**, so none of the cross-page reconciliation
obligations apply. **No curve is digitised and no figure is used for anything**,
the paper's only figure with content is Fig. 1, a schematic checkerboard of
surface atoms with no numbers on it. **No page image is committed anywhere.**

## Scope, decided before transcription

Forty-three journal pages, twenty-five tables. Most of it is an experimental
campaign, and from journal page 1393 on it is adsorption on platinum, mostly
chemisorption, with no isotherm table.

This page is about **the isotherm and the constants derived from it**: the theory
of journal pages 1368–1376 (Cases I–VI, eqs. 1–30), eqs. (31)–(39) and Tables II–XI, XIII–XXII.
Table XXV is carried for one reason, it exercises eq. (37) on a *third*
adsorbent, and Tables I, XII, XXIII and XXIV are **scoped out and not
transcribed**. The decision was taken the way the brief asks: *prefer whatever
lets you test rather than restate*. Restating $q_\mathrm{cal}$ would be restating
a fit.

## What the page establishes

**1. Langmuir stages a fair contest and wins it, by a factor 3.82 <!-- claim: t7_F_over_L -->.** Table VII carries two
extra columns in which he fits Freundlich's $q_F$ = `8.4 p^0.417` to the *same*
eleven points with the *same* number of parameters and prints the residuals
beside his own. That is a discrimination, because it can fail. Reproduced with
**both** forms refitted optimally, neither of his two fits is the least-squares
optimum, and a rival should be beaten at its best, the best two-parameter
Freundlich is **3.8235 <!-- claim: t7_F_over_L --> times worse in RMS** on Table VII and worse on **13 <!-- claim: disc_n_langmuir_wins --> of the
14** isotherms with four or more observations (median 2.1211 <!-- claim: disc_median_ratio -->). The one exception is
Table XIII, which is exactly the table journal page 1388 says "do not give a
straight line when $p/q_\mathrm{obs}$ is plotted against $p$". Null baselines
beside every ratio: a constant is 19.4 <!-- claim: t7_null_mean --> times worse than Langmuir on Table VII and a
proportional law 26.8 <!-- claim: t7_null_kp --> times, and both nulls lose to Langmuir on every isotherm.

**2. Langmuir argues from the amounts, and the margin is thin.**
Nothing in the chain $b \to b' \to N_0 \to \beta$ is adjustable: $b$ from the
isotherm, $s$ from a ruler, eq. (37) from Avogadro's number, and the denominator
from **liquid densities**, which contain no adsorption in them: one molecule per
$d^2$, with $d$ the cube root of the volume per molecule (journal page 1391, "assumed
cubical"). $\beta$ comes out below one on all twenty entries, and from that Langmuir
concludes that "the amounts of gas adsorbed are always less than the amounts needed
to form a monomolecular layer". The tightest row has $\beta$ = 0.857 <!-- claim: beta_max -->, a
headroom $1/\beta$ of only 1.1667 <!-- claim: beta_headroom -->. With a count for close-packed spheres
that fill the same liquid volume it is 0.935 <!-- claim: beta_max_close_packed -->, and the headroom
6.9 <!-- claim: headroom_close_packed_pct --> %. $b$ is the fitted asymptote, not a measured amount. $\beta$ is an
average over the whole area: Langmuir reads the low and variable values as adsorption
on part of the surface only (journal page 1391), in the manner of his Case II or Case III, so $\beta$ below one shows that there
is less gas than one full layer, not that every patch is one molecule thick. The correction goes the right way: the paper says the mica
figures are "10 to 30% too high" because the blank was never subtracted, which lowers
that worst $\beta$ further (the notebook prints by how much), and no correction is
applied anywhere on the page.

**3. Langmuir's Case VI *is* the BET isotherm, twenty years early.** The 1918 paper
does not say this, of course; the identity is known from later literature and is
checked here against his printed coefficients. Eqs. (26), (29) and (30), with
Langmuir's own stated assumption $\sigma_3=\sigma_4=\dots=\sigma_2$, become

$$\frac{N\eta}{N_0} \;=\; \frac{c\,x}{(1-x)\bigl(1+(c-1)x\bigr)},
\qquad x = \sigma_2\mu \;(= p/p_0 \text{ by eq. } 39),\qquad c = \sigma_1/\sigma_2,$$

with a `sympy` residual of identically zero. **Five** separate symbolic checks,
each of which can fail and each with a break row that moves it: eq. (26) really
follows from eqs. (22)–(25); eq. (30)'s $a$, $b$ **and** $c$ really are the
coefficients of eq. (29), three printed expressions of which the paper gives only the first step;
both of the paper's collapse claims about eq. (30) hold exactly; and the same
occupancy ladder summed **to infinity in closed form**, with no truncation
anywhere, gives $cx/[(1-x)(1+(c-1)x)]$ exactly, so the identity does not depend
on stopping eq. (29) at $b$. A numerical ladder summed term by term, sharing no
algebra with either closed form, returns the same answer to summation round-off, below 1e-13 <!-- claim: caseVI_series_vs_closed_form -->.

**The collapse is Langmuir's own, and so is its consequence.** Journal page 1375,
printed immediately under eq. (30) and read here on a 300 ppi crop: *"If
$\sigma_1$ and $\sigma_2$ are different, but all subsequent values of $\sigma$
(i. e., $\sigma_3$, $\sigma_4$, etc.) are equal to $\sigma_2$, then all the
coefficients in (29) after b are zero."* He states the assumption **and** that
under it the series terminates, which is what licenses truncating eq. (29) at
$b$. (Journal page 1374 carries the weaker physical motivation for the same
collapse; the page quotes both and rests on the stronger.)

That the two theories are related the 1938 paper says itself: its Section II is headed
*"Generalization of Langmuir's Theory to Multimolecular Adsorption"*, read here on a
300 ppi crop of journal page 311. That Langmuir's own Case VI contains the BET
equation is also known: Swenson and Stadie (*Langmuir* **35**, 5409, 2019, Supporting
Information) list BET as the special case of Case VI in which only the first layer
differs. This page checks it symbolically against his printed eqs. (29) and (30), and
computes how far apart the two equations are at his pressures. Everett, "The case for
Langmuir's case VI", *Langmuir* **6**, 1729 (1990), is on the same equation by its
title and was not read.

**4. The isotherm cannot tell Case I from Case VI at these pressures.** Eq. (39)
gives $\sigma\mu = 1$ at saturation, so Table XXI's liquefied-gas values of $\sigma$ invert
through eq. (3) into the saturation pressures the paper never prints
($p_0$ for nitrogen at 90 K comes out **3.775 <!-- claim: p0_N2_90K_atm --> atm**). **Every pressure in the
isotherm tables lies below $p/p_0$ = 1.6e-3 <!-- claim: x_max_anywhere -->**, and the
largest difference between Case VI and Case I there is **0.160 <!-- claim: departure_max_pct --> %**. Measured against the observational scatter: the
smallest ratio of scatter to theory separation is **12.2 <!-- claim: scatter_over_sep_min -->**, and on
Table VII, the best nitrogen set, it is **1104 <!-- claim: scatter_over_sep_t7 -->**. The reason is that the
two equations describe the same film there: with the second layer held as in the
liquid, Case VI puts at most about 0.15 <!-- claim: share_above_first_max_pct --> % of the adsorbed molecules above the first
layer (the share is $p/p_0$ itself; the notebook sums the ladder). Langmuir states
beforehand that at pressures much below saturation the surface tends to become covered
with a single layer (journal page 1374).

*Two scopes, kept apart on the page.* The separation column needs a fitted
isotherm, so it exists only for the **18** eq. (31) entries of Bulb A, Tables
XIII and XVI use eq. (33) and the blank bulb $A'$ ran higher than $A$ in all
ten <!-- claim: blank_tables_higher --> tables that have a blank series. $p/p_0$ needs no fit and no bulb, so it is computed over **every pressure
in the isotherm tables**: 30 table/gas/bulb entries, 124 pressures, both isotherm
forms. Widening the scope does not move the maximum: the eq. (33) tables and the
blank bulb both stay below the headline entry, Table XI.

**The same comparison with refitted constants.** Both models are refitted to Table VII
from scratch, on a log grid with a Brent refinement. With $p_0$ fixed by Table XXI and
$c$ and $v_m$ free, the multilayer equation returns the Case I constants: $c$ equals
$ap_0$ and $v_m$ equals $b$ (both printed in the notebook), and its RMS over that of the
best Case I is **0.99999 <!-- claim: t7_BET_free_over_L -->**. $\sigma_2$ is an input here; what the data would allow
with it free as well is not computed. The test has power: fed a curve Case VI
generated up to a relative pressure of three tenths, the ratio collapses to below 1e-9 <!-- claim: t7_BET_free_over_L_multilayer -->.
The Case I side of it is also a second, independent route to the fit of the
discrimination (different objective assembly, different search); the two agree to
below 1e-12 <!-- claim: t7_L_second_route_rel -->.

**The input a sceptic should attack first is attacked on the page.** The
recovered $p_0$ all come from Table XXI, whose vapour pressures Langmuir does not
print. At 155 K nitrogen, carbon monoxide, argon and oxygen are above their critical
temperature, so these four values are extrapolated vapour pressures and not saturation
pressures. The conclusion does not depend on them, and the page measures that rather
than asserting it (carbon dioxide at 155 K is a separate case, treated below): the headline maximum comes from Table XI, carbon dioxide at
155 K, whose recovered $p_0$ is the **smallest** in the whole set and whose
Table XXI value of $\sigma$ (`16.5` s) is the largest; **discarding every 155 K row
outright** moves the maximum $p/p_0$ *down* to 7.7e-4 <!-- claim: x_max_90K_only -->, the largest
departure down to 0.082 <!-- claim: departure_max_90K_only --> % and the smallest scatter-to-separation ratio *up* to
31.1 <!-- claim: scatter_over_sep_min_90K_only -->. And the four 155 K permanent-gas rows, precisely those with the largest
recovered $p_0$, carry the *smallest* values of $p/p_0$ in the table
(1.2e-6 <!-- claim: x_max_155K_permanent_gases --> at most), so dropping them can only lower the maximum.

*And the direction that would weaken it, which a sensitivity that only drops rows
never probes.* At 155 K the "liquefied gas" of eq. (39) is a **supercooled**
liquid for CO₂; eq. (39) and BET's $p_0$ both mean the liquid, so the page's
reading is the self-consistent one, but the honest question is how wrong it would
have to be. Root-found on the exact expression: parity (scatter = separation) on
the tightest entry needs the recovered $p_0$ to be a factor **12.14 <!-- claim: p0_shrink_factor_for_parity --> too high**. At
these $x$ the separation is very nearly proportional to $1/p_0$, so that factor
lands close to the scatter/separation ratio itself: it is **not**
independent information, it is that ratio restated in the units a sceptic of
Table XXI would use, and the page says so.

Solid carbon dioxide at 155 K has a vapour pressure of about 0.016 <!-- claim: p0_solid_co2_atm --> atm, 6.9 <!-- claim: p0_liquid_over_solid --> times lower than the value from Table XXI. With the second layer held as in the solid the ratio is 1.8 <!-- claim: scatter_over_sep_min_solid --> and the largest difference between the two equations is 1.1 <!-- claim: departure_max_solid_pct --> %. The data still cannot choose, but the margin is small. The vapour pressure is from the Antoine constants of the NIST Chemistry WebBook, which cites Giauque and Egan (1937); that article was not read. Methane at 90 K is only 0.7 K below its triple point; so close to it the vapour pressures of solid and liquid are nearly equal, and its entries are not changed.

The ratio of the two isotherms is strictly increasing in $x$ (proved: the
derivative's numerator is $c(c-1)x^2+2(c-1)x+2>0$), so the maximum over a table
is *at* its highest pressure, an argument, not a sampled maximum. One per cent
separation is root-found at $p/p_0$ = 0.0098993 <!-- claim: x_1pct_rootfind --> against the closed form
$1/101$ valid as $c\to\infty$; that is **1114 <!-- claim: p_1pct_over_p_max --> times** the highest pressure
Langmuir reached on Table VII. Reading it off a 40-point log grid instead is 6.26 <!-- claim: x_1pct_sampling_error_pct --> % out, and
both numbers are printed in the same sentence.

## Four printed defects, reported and none repaired

**Eq. (15).** Printed as $t = \frac{N_0}{N\nu_1(1+\sigma_1\mu)}
\ln\frac{\theta'}{\theta_1-\theta'}$. Put $\theta'=\tfrac12\theta_1$ into it,
which is exactly what Langmuir says he does two lines below, and the logarithm
is $\ln 1 = 0$, so it gives $t_{1/2}=0$ and *not* eq. (16). It also gives
$t=-\infty$ at $\theta'=0$, where the integration starts. Pinning what is not
free (eq. 14 is an ODE; eqs. 7, 10 and 16 are printed), the only free thing left
is the numerator inside the logarithm, and putting $\theta_1$ there
makes $t(0)=0$ and returns eq. (16) exactly. The page does not
argue this: it **marches eq. (14)** with a `newton`-solved implicit step and
compares against both branches, then root-finds the half-coverage time **on the
marched trajectory**: a discretisation gap from eq. (16) of 1.875e-3 <!-- claim: t_half_march_vs_eq16_rel -->
at 1600 steps that halves with $\Delta t$ (observed order 1.005 <!-- claim: t_half_march_order --> from
successive differences on 200 to 1600 steps), and whose Richardson value lies
at most 5e-5 <!-- claim: t_half_richardson_vs_eq16_rel --> from eq. (16). That is the independent confirmation. The cell also
inverts the *closed form* at half coverage and gets at most 1e-14 <!-- claim: t_half_closed_form_vs_eq16_rel -->, and
labels it an **algebraic identity that could not have failed**, evidence for
nothing, kept only because it closes the algebra of eqs. (7), (10), (14) and
(16). The correction is labelled an inference. The paper does not test eqs. (14) to
(16): the uptake curve it prints for nitrogen on mica (journal page 1381) is ascribed
to slow diffusion between the mica strips.

**Table IV's $b$ = `58.3`.** Tables IV, V and XVII have exactly **two**
observations, so the line is not fitted but *determined*. Table IV's two points
and the paper's own $b'$ = `100.0` give two values of $b$ that agree to
0.011 <!-- claim: t4_two_route_b_rel_pct --> %, while the printed `58.3` is 1.40 <!-- claim: t4_b_printed_dev_pct --> %
from both. Rounding of the two observations does not allow `58.3`. The printed $b$ of
Tables V and XVII lie inside their ranges, although that of Table V is further from its
two-point solution than Table IV's (the notebook prints the three ranges).
None of the three tables has a $q_\mathrm{cal}$ column.

**Table XX's $\beta$ = `0.36`** for methane on glass, where the paper's own
$N_0$ and its own methane monolayer count give a different value (printed in the
notebook). Proved twice: the $\beta$ identity is exact on 22 <!-- claim: beta_n_exact --> of the 23 rows,
and journal page 1391's claim that the adsorption order "is the same in all three
sets of experiments … as indicated by $b'$, $N_0$ or $\beta$" holds under $b'$
and $N_0$ in all three sets and under the recomputed $\beta$ in all three, but
**breaks in one set under the printed $\beta$**.

**"(100 bars) … 0.20"** on journal page 1384. For eq. (31),
$d\ln q/d\ln p = 1/(1+ap)$ exactly; with Table VII's own $a$ = `0.156` the printed
`0.684` at 3 bars is reproduced (0.6812 <!-- claim: slope_at_3bars -->), but `0.20` corresponds to **25.64 <!-- claim: p_for_slope_020 --> bars**,
not to the printed 100, where the printed value is 3.32 <!-- claim: slope_100_factor --> times what the
same curve gives. The points themselves give 0.19 <!-- claim: slope_top_two_points --> between the two highest pressures of Table VII. The printed `0.20` is close to that. Table VII has no point at 100 bars. The cause of the difference is not established.

## And, kept separate from those, one pattern whose cause is not established

**The $\sigma$ column** of Tables XVIII–XX runs systematically low: eq. (38)
reproduces all 21 cells to 3.77 <!-- claim: sigma_max_abs_rel_pct --> %, and **18 <!-- claim: sigma_n_below --> of the 21** printed values lie below
the computed one. That pattern is real and is not a coin toss. Its cause is not established. Cutting the computed value at the printed granularity gives 15 <!-- claim: sigma_trunc_reproduces --> of the 21 cells, rounding it gives 11 <!-- claim: sigma_round_reproduces -->, and rounding it after one common factor on eq. (38), chosen to give the most agreement (§6.3 prints it), gives 19 <!-- claim: sigma_round_factor_reproduces -->. The three worst rows (10,000; 10,000; 26,000) are three of the 15 <!-- claim: sigma_n_two_figures --> cells that are printed to two significant figures or fewer. The page counts the pattern separately from the four defects.

## What pymrm adds

Nothing to the isotherm. Eqs. (9), (26), (29), (31) and (33) are closed forms in
one variable. The isotherms have no grid, no boundary condition and no transport;
only eq. (14) is marched in time. pymrm is used in three places: `newton` with
`NumJac` for the fits, `newton` for the implicit steps of the march, and
`pymrm.checks.find_roots` for the crossings. What matters in each is which
computation is done. For the fits the page checks the solver: a Brent root-find
on the same objective gives the same constants. In the other two places a scalar
solver would do. First, a fit
that shares no algebra with Langmuir's linearisation: that independence is in
the *objective* (on $q$, not on $p/q$), and the break table carries the row that
refits his way and moves the discrimination metric. The amplitude is profiled out
and the remaining stationarity condition is root-found twice, with `newton` and
with Brent, agreeing to below 1e-9 <!-- claim: fit_two_route_max_rel --> over 29 fits; **that** number is a
root-finder cross-check and nothing more, because both solvers are handed the
same objective, the same profiled amplitude and the same central-difference
derivative and differ only in how they iterate. The page says so where it prints
it. Then eq. (14) integrated rather than quoted, which is how eq. (15) is
disproved, with `pymrm.checks.observed_orders` giving the order of the march from
successive differences; and `pymrm.checks.find_roots` for every crossing, where a
sweep would have been wrong. The fourth thing is not pymrm at all: the known
Case VI ≡ BET identity, checked with `sympy` and a change of variables the paper itself
supplies, shows why the isotherm cannot choose between Langmuir's two equations at his
pressures. With the second layer held as in the liquid, both describe a single layer.

Fitting eq. (29) to Table VII with $p_0$ taken from Table XXI returns the Case I
constants: $c$ equals $a p_0$ and $v_m$ equals $b$. The data say nothing new about the
upper layers there; $p_0$ is an input from Table XXI.

## Corrections

- 2026-11-17. The notebook said "every fit above was root-found TWICE -- pymrm's newton and a bracketing Brent solve". On two of those fits (Freundlich on Tables VI and X) `newton` stopped at its iteration cap without reporting convergence, and the page compared its last iterate with Brent's root without checking that status. No fit value changes: every fit takes Brent's root, and that last iterate already lay within the stated bound of it. The fits now run `newton` with `stagnation=True`, and every `newton` call raises unless it reports success; every fit converges, and the two solvers still agree to below 1e-9 <!-- claim: fit_two_route_max_rel -->.
- 2026-12-23. The page said that the paper's central conclusion was "the isotherm shows the film is one molecule thick" and that the isotherm "was blind to the question the paper is about". Langmuir argues from the amounts, which stay below one monomolecular layer (journal page 1391). At his pressures, with the second layer held as in the liquid, both of his equations describe a single layer, which is why the isotherm cannot choose between them.
- 2026-12-23. The page said that "the film being one molecule thick is what $\beta$ shows". $\beta$ is an average over the whole area: it shows less gas than one full layer, and Langmuir reads the low values as adsorption on part of the surface.
- 2026-12-23. The page said that it does not fit eq. (29) and that any fit would return an arbitrary $c$. It does fit it to Table VII, and $c$ is as well determined as $a$, because $c = a p_0$; the input the data do not supply is $p_0$.
- 2026-12-23. The page said that the paper never measures a rate. Journal page 1381 prints the uptake of nitrogen on mica against time, and page 1380 that of oxygen by the iron strips; Langmuir ascribes the first to diffusion between the mica strips.
- 2026-12-23. The page called Table XXI a result derived from Langmuir's own measurements and named one external input. Table XXI is calculated from vapour pressures of the liquefied gases that he does not print, so there are two external inputs.
- 2026-12-23. The page said that the $p/q$ plot favours the low-pressure points. The weight of a residual in $q$ is proportional to $p/q^2$, smallest at $ap = 1$; on Table VII the highest pressures count most.
- 2026-12-23. The page called the identity of Case VI with the BET equation its own result. It is in print: Swenson and Stadie (2019), Supporting Information.
- 2026-12-23. The page called the layer behind $\beta$ close-packed and advised a close-packing count. Langmuir counts one molecule per $d^2$, a square array of cubes; a count for close-packed spheres is 8.4 <!-- claim: close_packed_count_drop_pct --> % lower.
- 2026-12-23. The page said that Table IV is the only mica table without a $q_\mathrm{cal}$ column and that Tables V and XVII pass the test that Table IV fails. Table V has no such column either, and its printed $b$ is further from the two-point solution than Table IV's; what separates them is the rounding of the observations.
- 2026-12-23. The notebook put the worst $\beta$, corrected for the blank bulb, between `0.600` and `0.771`, by taking off 30 and 10 %. A value that is 10 to 30 % too high has to be divided by 1.3 to 1.1; the notebook prints the range.
- 2026-12-25. The page said that "A two-significant-figure life in Table XXI cannot be wrong by a factor" as large as its margin, so that the conclusion was not close to the edge in either direction. The Table XXI value for carbon dioxide at 155 K is a liquid's, and the stable phase there is the solid, whose vapour pressure is 6.9 <!-- claim: p0_liquid_over_solid --> times lower; with the second layer held as in the solid the scatter is 1.8 <!-- claim: scatter_over_sep_min_solid --> times the largest separation, so the margin is small.
- 2026-12-25. The page said that the three worst values of $\sigma$ "are exactly the rows he prints to one or two significant figures" and that "He discarded figures; he did not miscompute them." Fifteen <!-- claim: sigma_n_two_figures --> of the 21 cells are printed to two significant figures or fewer, and the three worst rows are three of them. The cause is not established: cutting reproduces 15 <!-- claim: sigma_trunc_reproduces --> cells, rounding 11 <!-- claim: sigma_round_reproduces -->, and rounding after one common factor 19 <!-- claim: sigma_round_factor_reproduces -->.
- 2026-12-25. The page said that the blank bulb "ran higher than $A$ on six tables". It ran to a higher pressure than bulb $A$ in all ten <!-- claim: blank_tables_higher --> tables that have a blank series.
- 2026-12-25. The page said of Case VI and the BET equation "and this is the whole of the difference". Brunauer, Emmett and Teller also relate $c$ to the heat of adsorption (journal page 313, note 16) and give an equation for a limited number of layers.
- 2026-12-25. The page said that the $q_F$ column of Table VII was read off the drawn line and not computed from the formula. The column is headed with the formula, from which it departs by up to 1.32 %; the cause is not established.
- 2026-12-25. The page said that from journal page 1393 on "it is irreversible chemisorption on platinum with no isotherm in it at all". Only oxygen is called irreversible (journal page 1399); platinum cooled by liquid air adsorbs carbon monoxide in much the same way as glass does (journal page 1400); and Table XXV, on platinum, is used here. The sidecar of that table also quoted journal page 1399 for a sentence that is on journal page 1402.

## Caveats worth reading before reusing anything

- **Tier 5, and only one column of it is measurement.** $q_\mathrm{obs}$ is
  measured. $a$, $b$, $b'$, $\sigma$, $N_0$, $\beta$ and Tables XXII and XXV are
  derived by Langmuir from his measurements (Table XXII with Table XXI); Table XXI is
  calculated from vapour pressures of the liquefied gases that he does not print.
  Reproducing one is reproduction, never validation.
- **The mica numbers are uncorrected** ("10 to 30% too high", the paper's own words),
  and one Table IX point is disowned by the paper; it is kept, flagged, and the
  discrimination reported with and without it.
- **Two external inputs.** The vapour pressures behind Table XXI give every $p/p_0$;
  the monolayer counts make $\beta$ a test. The counts come from liquid densities, and only nitrogen's molecular volume (`35.5`
  cu. cm.) is printed. Those of the five other gases are **recovered** by inverting the printed
  counts and labelled recoveries; nothing depends on them, since $\beta$ uses the
  printed counts. Table XXII's combining rule for its three multi-$\sigma$ cells
  is likewise unprinted, and the geometric mean is stated as a reconstruction.
- **Origins cited but not consulted:** Freundlich, *Kapillarchemie* (1909), read
  only through Langmuir's restatement and Table VII's $q_F$ column; Eucken
  (1914); Bakker (1915); Haber (1914); Knudsen (1910); Meyer's *Kinetic Theory of
  Gases* (1899); and Langmuir's own Parts I and II. Nothing here derives from any
  of them.
- **`J1.3` is read but not loaded.** No dataset of `J1.3` is loaded and no number
  of `J1.3` is retyped; the Case VI identity is verified against Langmuir's own
  eq. (30).
- **This page is not a rate.** The linear-driving-force constant is `J1.5`,
  breakthrough with a linear isotherm `J1.7`, and a column with Langmuir mixtures
  at local equilibrium `J1.9`.

## One thing this page checked for somebody else

Rawlings & Ekerdt, *Chemical Reactor Analysis and Design Fundamentals* (2nd edn),
book page 443, state that the Danckwerts boundary conditions "were derived at
least 45 years prior to Danckwerts in a classic paper by Langmuir [22]".
**That paper is not this one.** Their reference [22] is *Langmuir, I., "The
velocity of reactions in gases moving through heated vessels and the effect of
convection and diffusion", J. Am. Chem. Soc.* **30**(11), 1742–1754 (1908), read
from their own bibliography, and 1953 − 1908 = 45 exactly. The 1918 paper on disk
contains no flow, no convection and no boundary condition of any kind: the words
"convection" and "flow" do not occur in its forty-three pages, "diffusion" occurs
three times and never in a transport equation, and the amounts are
measured on gas at rest. The claim bears on `A2.1`/`A2.2` and **cannot be settled from
this file**; settling it needs JACS **30**(11) 1742, which is not on disk.
Recorded on the case yaml as an acquisition target. `A2.1` and `A2.2` were not
touched.
