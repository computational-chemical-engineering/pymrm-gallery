# A2.4: Tanks in series

**Catalog ID:** `A2.4` · **Section:** A · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S1`, `S3`, `S5` · **Data tier:** 6 (no measurement used)

Built from Octave Levenspiel, *Chemical Reaction Engineering*, **3rd edition,
John Wiley & Sons (1999), ISBN 0-471-25424-X**, **Chapter 14 "The
Tanks-In-Series Model", sections 14.1 and 14.2**, book pp. 321–338, plus **book
p. 303 in Chapter 13**, which Fig. 14.7's own annotation names.

> **Origin not consulted.** The RTD of $N$ equal tanks, its means and variances,
> and the $F$ curve of Fig. 14.7 are attributed *by this book* to **MacMullin,
> R. B. and Weber, M., Jr., Trans. AIChE 31, 409 (1935)**. That paper is not on
> disk and was not read. Except for the relation $N \cong \mathrm{Pe}/2 + 1/2$ (Froment, De Wilde and Bischoff 2011),
> every equation on the page was read from the 1999
> monograph, on 600 dpi renders, the scan's native resolution. Nothing came from
> the text layer, which is excellent for prose and destroys every equation and
> subscript in the chapter (`pdftotext` returns Eq. 3 as `7. = (-&) NN e-tNli`).

## What the page shows

Levenspiel's worked example E14.4 represents a vessel with a mean residence time
of 60 s and a variance of 900 s² by four equal stirred tanks. **A mean and a
variance do not fix the outlet concentration of a first-order reactor at high
conversion, and the tanks-in-series fit can be wrong on either side.** Five tanks
of 9, 9, 9, 9 and 24 s have the same mean and variance, and at $k\bar t = 10$ they
let through 23.2 % <!-- claim: ambiguity_first_order_max_gap --> less than the four tanks. A vessel in which 4 % of the feed
bypasses five equal tanks of 12.5 s without delay has them too, and it lets through 6.5 <!-- claim: ambiguity_bypass_ratio_kt10 --> times as
much. All three vessels convert more than 95 % there, so the difference matters
for what is left in the outlet and much less for the conversion.

The tanks-in-series model has one adjustable number, $N$. Chapter 14 finds it from
two moments in worked example E14.4 and from a peak width in E14.3. Reproducing an
RTD from an $N$ fitted to that same RTD would be a goodness of fit, so the page does
not do it. It fits $N$ where E14.4 fits it and then asks what the fit is worth on
quantities held out of it.

- **Outlet concentration and conversion are different statements.** The gap of the
  five-tank chain is 23.2 % in first-order outlet concentration and only
  0.16 % <!-- claim: ambiguity_conversion_gap_kt10 --> in *conversion* (99.334 % against 99.488 %). For this chain and a
  first-order reaction the relative gap in conversion is largest near $k\bar t = 3.1$ <!-- claim: ambiguity_conversion_max_kt -->, where it is 0.43 % <!-- claim: ambiguity_conversion_max_gap -->.
- **The gap grows with conversion**: 1.53 % at $k\bar t = 2$, 69.7 % <!-- claim: ambiguity_conc_gap_kt50 --> at
  $k\bar t = 50$, so the value at $k\bar t = 10$ is not a maximum.
- **The limit over all chains of ideal stirred tanks** with $T = \sum t_i$ and
  $S = \sum t_i^2$ is closed form at first order: the lowest outlet concentration is
  $C/C_0 = e^{-k(T-\sqrt S)}/(1+k\sqrt S)$, approached by one 30 s tank followed by
  30 s of plug flow. It is 83.1 % <!-- claim: ambiguity_family_sup_gap --> below the four tanks at $k\bar t = 10$. Within chains of
  ideal stirred tanks, E14.4's two numbers fix the first-order outlet concentration
  only to within a factor of 5.9 <!-- claim: ambiguity_family_factor --> there; four equal tanks are the end of that range
  with the highest outlet concentration.
- **A vessel with bypass can lie outside this range.** The vessel with the 4 %
  bypass lets through 0.0434 <!-- claim: ambiguity_bypass_outlet_kt10 --> of the feed, against 0.0067 for the four tanks.
- **At second order the order of the tanks matters too**: the gap at
  $kC_0\bar t = 10$ is 6.1 % <!-- claim: ambiguity_second_order_max_gap --> with the 24 s tank last and 0.05 % <!-- claim: ambiguity_second_order_gap_large_first --> with it first.

The exit curves of the two chains differ by 6.9 % <!-- claim: ambiguity_rtd_peak_gap --> of the peak.

## Five printed defects, each proved from the book's own arithmetic

0. **An inverted modelling rule: the consequential one.** Fig. 14.7 (p. 327)
   carries, inside its own axes box, *"When $N > 50$ the curve becomes
   symmetrical in which case use fig. 13-11 with $N = \tfrac12(\mathbf{D}/uL)$"*.
   The ratio is upside down. The book proves it against itself twice: its own
   Fig. 13.12 (p. 303) prints $\sigma^2_\theta = 2(\mathbf{D}/uL)$ and Ch. 14
   prints $\sigma^2_\theta = 1/N$, which give $N = \tfrac12(uL/\mathbf{D})$; and
   under that corrected form the annotation's threshold $N>50$ is exactly
   $\mathbf{D}/uL < 0.01$, the limit printed in the heading of the section with that
   figure (the figure itself marks its 0.0128 curve with an arrow: 'Upper limit of D/uL
   for "small deviation from plug flow" assumption to apply'). Read literally the rule sends a reader at $N = 64$ to
   $\mathrm{Pe} = 0.0078$ instead of 128: 138 % <!-- claim: defect_fig147_printed_rule_reldev --> too high in outlet concentration
   (conversion 66.7 % <!-- claim: defect_fig147_printed_rule_conversion --> instead of 86.0 % <!-- claim: defect_fig147_tanks_conversion -->) at $k\bar t = 2$, first order, against
   0.053 % <!-- claim: defect_fig147_derived_rule_reldev --> for the corrected ratio. Reported, not repaired.
1. **A factor of two.** Section 14.2 (p. 328) prints, for equal final conversion,
   $V_{N\,\text{tanks}}/V_p = 1 + k\bar t_i = 1 + k\bar t/(2N)$. With the book's
   own $\bar t = N\bar t_i$ those differ by two. Expanding the book's own Eq. 9
   against plug flow gives $x/\ln(1+x) = 1 + x/2 + \cdots$ with $x = k\bar t_i$,
   so the **middle** expression is the wrong one; the right-hand form and the
   companion equal-volume formula $1+(k\bar t)^2/(2N)$ are correct as printed.
2. **A transposed digit.** Fig. E14.4b (p. 334) labels its top axis tick
   0.105 s⁻¹, on an axis ticked 0, 0.005, 0.010 at equal spacing. The book's own
   printed $E(t) = 3.2922\times10^{-6}t^3e^{-0.0667t}$ peaks at **0.0149138** s⁻¹
   (at $t = 44.9775$ s), so the tick is 7.04× the whole curve. It should read
   0.015. Note which coefficients: the *unrounded* 4⁴/(3!·60⁴) and 4/60 give
   0.0149361 and a ratio of 7.03, and the tick belongs to the printed curve.
3. **"$L = 272$ moles."** E14.2 (p. 331). The quantity is a distance along the
   Ohio River, and the Comment two lines below reads "$L \le 272$ **miles**". The
   value 272 is exactly right; only the unit is a slip.
4. **"$\Delta(\sigma^2) = 1000 - 100 = 900$ s."** E14.4 (p. 333). A variance
   carrying the unit of a time, the same class as (3), and the value is right.

A sixth item is a typesetting ambiguity rather than a defect: Eq. 11's prefactor
denominator is set as $(N-1)!\,\bar t_N$ with $N$ **lowered**, where $\bar t^{\,N}$
is required for the kernel to normalise. The book prints the raised form itself
five pages later in E14.4 (p. 334), which settles the reading.

None of the six is repaired in the transcription. Four of the five defects are in
the CSV as printed; the volume ratio of section 14.2 and Eq. 11 are formulas and are
quoted in the text only.

## What pymrm adds

- **The identity, and the correction of the chapter's own conversion rule.** $N$
  equal tanks in series *is* `construct_convflux_upwind` + `construct_div` on
  $N$ cells, exactly, so the model's numerical diffusion is $u L/(2N)$ and the
  equivalent Péclet number is $\mathrm{Pe} = 2N$, which is Fig. 14.7's printed
  annotation the right way up (defect 0 above). The relation itself is known: equal variances give $N \cong \mathrm{Pe}/2 + 1/2$
  (Froment, De Wilde and Bischoff 2011, p. 705, eq. 12.7.2-7b), and $\mathrm{Pe} = 2N$ is its limit
  for many tanks. With the ratio corrected, the
  two models' first-order outlet concentrations differ by 0.71 % <!-- claim: disp_reldiff_window_max --> at worst for $N\ge16$,
  $k\bar t\le2$, and by 44 % <!-- claim: disp_reldiff_max --> at $N=2$, $k\bar t=5$ (4.0 % <!-- claim: disp_conversion_diff_max --> in conversion). Part of
  this last gap comes from the matching rule: at equal closed-vessel variance it is
  25.6 % <!-- claim: disp_reldiff_max_equal_variance -->. Matching on the
  closed-vessel variance or on the conversion instead of on the small-deviation
  variance shifts Pe by an $O(1)$ offset (at $N=64$: 1.01 on the variance; on the conversion 1.34 at $k\bar t = 0.5$), so the three
  rules agree to $O(1/N)$ relatively and the page says so.
- **A caution about outflow boundaries.** The usual PDE outflow, zero-gradient,
  reconstructs the exit face to second order: right for a discretised PDE, wrong
  when the cell count is a physical parameter. At $k\bar t = 2$, first order,
  the concentration in the last tank is **5.9 % <!-- claim: outflow_bc_relerr_N2 -->
  too high at $N=2$ and 3.8 % <!-- claim: outflow_bc_relerr_N4 --> at $N=4$**, and this error decays as
  $N^{-0.87}$, i.e. it is indistinguishable from ordinary discretisation error and
  is not it. The value on the exit face, which is what leaves that model, is
  5.9 % <!-- claim: outflow_face_relerr_N2 --> too low at $N=2$ and 1.9 % <!-- claim: outflow_face_relerr_N4 --> at $N=4$. `model.py` uses the boundary `{"outflow": True}` (pymrm pitfall P6);
  the page also builds the stirred exit by hand (no flux on the exit face, the
  outflow as a `construct_coefficient_matrix` sink) and shows that the two are
  the same operator.
- **Steady TVD by Newton.** The dispersion vessel uses `ConvFluxTVD` with
  `newton(..., damping="monotone")` (pitfall P10). The same discrete equations
  solved by deferred correction agree to below 1e-9.

## Reproduce

```bash
cd pages/A2.4-tanks-in-series
jupytext --sync index.py      # index.py is the source; index.ipynb is paired with it
jupyter nbconvert --to notebook --execute --inplace index.ipynb
GALLERY_OFFLINE=1 python -m pytest -q test_model.py
```

The model (`Cascade`, `dispersion_exit`) is in `model.py`. Runtime about 8 s,
most of it in the dispersion root-finds. Two consecutive executions
give identical content and an identical `agreement.json`; nothing here is
stochastic and the seed is set anyway.

## What this page cannot conclude

- **Nothing is validated against experiment.** The worked examples
  contain no measurement with a source. The problems print tracer tables, also without
  a source, and Problems 14.10 and 14.11 ask for the conversion both from the fitted
  tanks and directly from the table; this page does not use them. Every comparison is against the book's arithmetic or an analytical
  limit.
- **Independence is assumed, not tested.** Levenspiel's own footnote flags laminar
  flow as a case where it fails; the additivity check would pass anyway.
- **The equal-tank assumption cuts both ways.** The page cannot say the vessel *is*
  four equal tanks either, only that the two chains are indistinguishable by the
  two-moment method.
- **Fig. 14.3's $E_{\theta,\text{inf}}$ annotation is not settled.** The figure
  draws both inflection points, the left one lower than the right one, but prints one
  ratio for them: 0.55 for $N=4$ and 0.61 for $N\ge10$, with the arrow at the
  right-hand point. At $N=4$ the two heights are 0.427 <!-- claim: fig143_Einf_lo_N4 --> and 0.694 <!-- claim: fig143_Einf_hi_N4 --> of the maximum, so
  0.55 is neither. The page reports both heights and does not score the annotation.
- **E14.3 is not reproduced here.** It fits a recycle model to a curve with three
  peaks; its inputs are printed on Fig. E14.3a.
- **Exact reproductions are bounds, not values.** Several claims reproduce a
  printed number to 0; they are bounds at 1e-12 with their basis, checked on every
  run. Five identities no break row can move are registered as structural.

## Corrections

- 2026-12-23: said Chapter 14 contains no measurement of any kind. Its problems print
  tracer tables (14.1, 14.8, 14.10 and 14.11), without a source.
- 2026-12-23: called the four-tank fit the least-converting vessel with E14.4's two
  moments and the conservative end. That holds for chains of ideal stirred tanks at
  first order only; a vessel with a 4 % bypass and the same moments converts less.
- 2026-12-23: gave 138 % (the printed rule of Fig. 14.7), 0.71 % and 44 % (tanks
  against dispersion) as differences in conversion. They are differences in outlet
  concentration.
- 2026-12-23: said Fig. 14.3 draws a single inflection level. It draws two and prints
  one ratio for them.
- 2026-12-23: said Chapter 14 fits $N$ three times, in E14.1, E14.2 and E14.4, and
  from data only in E14.4. E14.1 and E14.2 find no $N$; E14.4 finds it from two
  moments and E14.3 from a peak width.
- 2026-12-23: said the data of E14.3 exist only as a curve. Its inputs are printed as
  numbers on Fig. E14.3a.
- 2026-12-23: said all seven annotations of Fig. 14.3 are reproduced. The five
  algebraic ones and the 2 % threshold are; the two printed inflection heights are not.
- 2026-12-23: said pymrm has no pure-outflow boundary condition. It has
  `{"outflow": True}`, which `model.py` uses.
- 2026-12-23: said the closed-form bound holds for any staged model fitted on a mean
  and a variance. It holds for a first-order reaction in a chain of ideal stirred
  tanks without bypass or recycle.
- 2026-12-25: said "the relative gap in conversion never exceeds 0.38 % anywhere". That
  was the largest of seven tabulated points. For the chain of 9, 9, 9, 9, 24 s and a
  first-order reaction the gap is largest near $k\bar t = 3.1$ <!-- claim: ambiguity_conversion_max_kt -->, where it is 0.43 % <!-- claim: ambiguity_conversion_max_gap -->.
- 2026-12-25: said "`order_n` takes any pointwise rate". It solves a power-law rate
  $kC^n$ with $n > 0$ and raises when Newton fails; another rate needs an override of
  `Cascade.reaction` that sets negative concentrations to zero.
- 2026-12-25: listed multistage extractors, absorbers and pharmacokinetic compartments
  under Reuse. `Cascade` holds one species in one once-through stream and cannot represent
  them without extra coupling terms.
- 2026-12-25: said "it costs 5.9 % of the outlet concentration at N = 2 and 3.8 % at N = 4"
  for the zero-gradient outflow. Those are the errors of the last tank, which is too
  high. The value on the exit face, which is what leaves that model, is 5.9 % <!-- claim: outflow_face_relerr_N2 --> too low at N = 2 and 1.9 % <!-- claim: outflow_face_relerr_N4 --> at N = 4.
- 2026-12-25: said the raised form of Eq. 11 is printed "two pages later in E14.4" and Fig. 14.8 is on
  "(p. 328)". The raised form is on p. 334, five pages later, and Fig. 14.8 is on p. 329.
- 2026-12-25: said the printed defects "are carried in the CSV exactly as they appear".
  Four of the five are; the volume ratio of section 14.2 and Eq. 11 are formulas and are
  quoted in the text only.
