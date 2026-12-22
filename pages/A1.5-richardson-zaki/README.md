# A1.5, Richardson–Zaki

**Richardson and Zaki's law `V_c = V_i ε^n` gives the settling or fluidising velocity
`V_c` of uniform spheres at voidage `ε`; with `n` from the Reynolds number and the ratio
`d/D` of particle to tube diameter it reproduces the 58 <!-- claim: n_rows_nonoil --> slopes `n` they
measured outside two oils to 1.2 <!-- claim: corr_nonoil_mean_abs_pct --> % on average. That is a fit
residual, because the law was fitted to these slopes, and it beats a constant `n` by a
wide margin only for `1 < Re < 200` (2.1 <!-- claim: eq38_rz_rms_pct --> % against
15.8 <!-- claim: eq38_null_rms_pct --> % rms; 0.95 <!-- claim: eq33_rz_rms_pct --> % against
3.07 <!-- claim: eq33_null_rms_pct --> % below `Re = 0.2`). The authors set `V_i` equal to the terminal
velocity `V_0` in sedimentation, and `log V_i = log V_0 - d/D` in fluidisation. Their
sedimentation tables do not decide between the two: the wall coefficient is
-0.24 <!-- claim: wall_alpha_sed_tableI --> when the line is forced through the calculated `V_0`,
and +0.93 <!-- claim: wall_tableI_offset_alpha --> when that `V_0` may be off by a constant factor.
Use the wall term for fluidised spheres only, because for the paper's six non-spherical
particles it makes `V_i` worse.**

The law is usually quoted as `u/u_t = ε^n`. The paper writes `V_c/V_i = ε^n` (eq. 29)
and prints the quoted form itself for viscous sedimentation at `d/D = 0` (page S98).
What is lost in quotation is the wall term between `V_i` and `V_0`.

Richardson and Zaki (1954) is a **data paper**: eight printed tables, 66 <!-- claim: n_comparisons --> measured
exponents, two wall laws, and only then the correlation, as five expressions,
one for each of 5 <!-- claim: rz_windows --> Reynolds windows. This page transcribes all eight tables off
600 dpi renders, certifies the transcription against identities the tables carry,
costs the correlation against a null model window by window, shows that the authors'
own tables cannot decide between the two wall laws, and puts the flux function into a
pymrm conservation law.

- **Structures:** `S1` (the pymrm solve; the correlation itself has no PDE in it)
- **Data tier:** 2, printed tables of the authors' own laboratory measurements
- **Nothing here is digitised.** No coordinate was read off a figure.

## Source, and which pagination is cited

**Richardson, J. F. and Zaki, W. N.**, *Sedimentation and fluidisation: Part I*,
Trans. Instn Chem. Engrs **32**, 35–53 (1954).

**The document on disk is the verbatim reprint** in *Trans IChemE* Vol. 75,
December 1997 Jubilee Supplement,
[doi:10.1016/S0263-8762(97)80006-8](https://doi.org/10.1016/S0263-8762(97)80006-8),
where the paper occupies **reprint pages S82–S100**. Every page carries the
original running footer `TRANS. INSTN CHEM. ENGRS, Vol. 32, 1954`, but **the
original page numbers 35–53 are nowhere printed on the reprint.** Nineteen
consecutive pages is consistent with 35–53; the page does not assert that range
as read. **Every page reference on the page and in the sidecars is a reprint
page, marked as such.**

**Origins cited but not consulted.** Figure 18, from which eqs. (35)–(39) are
fitted, carries Steinour's sedimentation slopes (ref. 4) and Lewis, Gilliland and
Bauer's fluidisation slopes (ref. 9) as well as the authors' own. Neither paper is
on disk. Nothing on this page separates their contribution from the authors' own,
because the paper does not.

## The correlation, as printed

```
log V_c = n log ε + log V_i                              (28)   the actual form

n = 4.65 + 19.5 d/D                        Re < 0.2      (33)
n = (4.35 + 17.5 d/D) Re^-0.03      0.2 < Re < 1         (37)
n = (4.45 + 18   d/D) Re^-0.1         1 < Re < 200       (38)
n = 4.45 Re^-0.1                    200 < Re < 500       (39)
n = 2.39                                  Re > 500       (34)

V_i = V_0                              sedimentation     (40)
log V_0 = log V_i + d/D                fluidisation      (41)
n = 2.7 K^0.16,  K = (π/6) d_s³/d_p³   non-spherical     (42)
```

Validity, stated by the authors: `Re` from 2e-4 to 7e3, `d/D` from 0 to 4e-2.
`Re` is built on the **terminal** velocity, so `n` does not move as the bed expands.

## What the page checks

| route | check | result |
|---|---|---|
| 1, measurement | eqs. (33)–(39) vs. the 58 <!-- claim: n_rows_nonoil --> non-oil measured slopes | mean **1.20** <!-- claim: corr_nonoil_mean_abs_pct --> %, worst 6.75 <!-- claim: corr_nonoil_max_abs_pct --> %, **but this is a FIT RESIDUAL**, see below |
| 1, measurement | the **wall coefficient α** through `log V_0` | sedimentation (Table I) -0.235 <!-- claim: wall_alpha_sed_tableI --> [-1.77 <!-- claim: wall_alpha_sed_tableI_ci_lo -->, +0.16 <!-- claim: wall_alpha_sed_tableI_ci_hi -->]; fluidisation +1.095 <!-- claim: wall_alpha_fluidisation --> [+0.83 <!-- claim: wall_alpha_flu_ci_lo -->, +1.50 <!-- claim: wall_alpha_flu_ci_hi -->] |
| 1, measurement | the same with one free offset in `log V_0` | sedimentation (Table I) **+0.93 <!-- claim: wall_tableI_offset_alpha -->** [+0.29 <!-- claim: wall_tableI_offset_ci_lo -->, +2.37 <!-- claim: wall_tableI_offset_ci_hi -->], with a residual of 0.0089 <!-- claim: wall_tableI_rms_offset --> against 0.0158 <!-- claim: wall_tableI_rms_origin --> decades: **the sedimentation tables do not decide between α = 0 and α = 1**; fluidisation +0.85 <!-- claim: wall_flu_offset_alpha --> [+0.50 <!-- claim: wall_flu_offset_ci_lo -->, +1.39 <!-- claim: wall_flu_offset_ci_hi -->] |
| 1, measurement | the paired wall test, which removes `V_0` | 12 <!-- claim: wall_paired_total --> pairs: a constant difference of 0.045 <!-- claim: wall_paired_const --> decades fits with rms 0.029 <!-- claim: wall_paired_const_rms -->, eq. (41) with 0.045 <!-- claim: wall_paired_eq41_rms --> |
| 1, measurement | eq. (41) on the non-spherical particles of Table V | α = 0.06 <!-- claim: nonsph_wall_alpha --> [0.05 <!-- claim: nonsph_wall_ci_lo -->, 0.08 <!-- claim: nonsph_wall_ci_hi -->]; rms 0.136 <!-- claim: nonsph_wall_rms_eq41 --> decades with eq. (41), 0.015 <!-- claim: nonsph_wall_rms_none --> without a wall term |
| 1, measurement | eq. (42) vs. Table VIII, with a null baseline | rms 1.59 <!-- claim: eq42_rms_pct --> % vs. a constant's 7.94 <!-- claim: eq42_null_rms_pct --> %, **but 1.60 <!-- claim: eq42_rms_pct_no_plates --> % vs. 2.66 <!-- claim: eq42_null_rms_pct_no_plates --> % once the plates are dropped** |
| 2, identity | eq. (39) at Re = 500 vs. the separately-stated eq. (34) | **-0.015** <!-- claim: crossover_Re500_pct --> %, but the two share Table VI's last row (`n0` = 2.39 <!-- claim: tableVI_top_n0 --> at `Re` = 489 <!-- claim: tableVI_top_Re -->), so this is a **transcription check**, not two independent fits meeting |
| 2, identity | Table VI × Table VII, `n0 = slope × \|(d/D)_{n→0}\|` | worst 0.635 <!-- claim: tableVI_VII_max_pct --> %, mean 0.196 <!-- claim: tableVI_VII_mean_pct --> % |
| 2, identity | branch continuity | **-13.9 <!-- claim: crossover_Re200_dD004_pct --> % jump at Re = 200 and d/D = 0.04**; -1.82 <!-- claim: crossover_Re02_pct --> % at Re = 0.2; +2.30 <!-- claim: crossover_Re1_pct --> % at Re = 1 |
| 2, identity | the 17.5 and 18 against the division displayed above them (4.35/0.25 and 4.45/0.25) | both **rounded up**, by +0.57 <!-- claim: coeff_175_vs_174_pct --> % and +1.12 <!-- claim: coeff_18_vs_178_pct --> % |
| 2, identity | `K` recomputed from the printed `d_s`, `d_p` and definition | **fails on 4** <!-- claim: K_identity_rows_bad --> rows, worst 45.6 <!-- claim: K_identity_max_pct --> %; the nominal sizes in Table V give `K` = 0.39 <!-- claim: K_nominal_cylinder --> for the 1/8 x 1/4 in. cylinder, and with the `K` of the definition eq. (42) is out by 4.1 <!-- claim: eq42_rms_pct_nominal_K --> % rms |
| 2, identity | transcription identities | locate the printed errors listed on the page; Stokes reproduces Table I to 0.67 <!-- claim: stokes_tableI_max_pct --> % and correctly **fails** on Table II, by 19 <!-- claim: stokes_tableII_settling_min_pct --> to 66 <!-- claim: stokes_tableII_settling_max_pct --> % |
| 4, digitised |, | **not used. Nothing on this page is digitised.** |

## The things a reader should take away

**The mean deviation of 1.20 <!-- claim: corr_nonoil_mean_abs_pct --> % is a fit residual and the page refuses to call it anything else.**
Eqs. (33)–(39) were fitted to these very slopes. The informative number is the
**null baseline** beside it, per Reynolds window:

| branch | correlation rms | constant-n rms |
|---|---|---|
| eq. (33) | 0.95 <!-- claim: eq33_rz_rms_pct --> % | 3.07 <!-- claim: eq33_null_rms_pct --> % |
| eq. (37), 5 <!-- claim: eq37_rows --> rows | 1.559 <!-- claim: eq37_rz_rms_pct --> % | 1.538 <!-- claim: eq37_null_rms_pct --> %, **decides nothing**; the gap reverses under two of the three sensitivities the page prints and splits under the third |
| eq. (38) | **2.11** <!-- claim: eq38_rz_rms_pct --> % | **15.80** <!-- claim: eq38_null_rms_pct --> %, this is where it earns its keep |
| eq. (34) |, | **it *is* the constant**; the mean of the measured slopes is 2.3900 <!-- claim: eq34_mean_slope --> |

Pooled over all non-oil rows, one constant n = 4.00 <!-- claim: null_pooled_constant_n --> gives 31.2 <!-- claim: null_pooled_rms_pct --> % rms against the
correlation's 1.78 <!-- claim: corr_nonoil_rms_pct --> %; quoting that alone would be misleading.

**The sedimentation tables cannot decide between the two wall laws.** Eqs. (40) and
(41) are the same statement, `log V_0 − log V_i = α d/D`, with α = 0 and α = 1. Forced
through `log V_0`, the Table I rows give α = -0.24 <!-- claim: wall_alpha_sed_tableI -->
[-1.77 <!-- claim: wall_alpha_sed_tableI_ci_lo -->, +0.16 <!-- claim: wall_alpha_sed_tableI_ci_hi -->]. Table I's `V_0` is a Stokes
value. With one common offset of -0.020 <!-- claim: wall_tableI_offset_b --> decades, which an error of 2.3 <!-- claim: wall_tableI_offset_d_pct --> % in
`d` would produce, the same rows give +0.93 <!-- claim: wall_tableI_offset_alpha -->
[+0.29 <!-- claim: wall_tableI_offset_ci_lo -->, +2.37 <!-- claim: wall_tableI_offset_ci_hi -->] with about half the residual, and with an offset per
particle +0.58 <!-- claim: wall_tableI_own_alpha --> [+0.00 <!-- claim: wall_tableI_own_ci_lo -->, +1.38 <!-- claim: wall_tableI_own_ci_hi -->]. An error in the
diameter or the viscosity is a possible origin of the offset, not a finding. Between the tubes of
one particle α = 1 predicts differences up to 0.0097 <!-- claim: wall_tableI_tube_span_max --> decades, and the
intercepts are printed to two or three decimals. The authors reason from their Fig. 20,
on which a wall term of this size does not show. So eq. (40) is the authors' statement, and the
tables neither support nor exclude it.

**Table II carries no information on it.** Its intercept column *is* its `log10 V_0`
column on the usable 14 <!-- claim: wall_alpha_sed_tableII_zero_rows --> rows, to the printed digits, across two and three tube
diameters per group. Fitted alone those rows give α = +0.009 <!-- claim: wall_alpha_sed_tableII --> [+0.000 <!-- claim: wall_alpha_sed_tableII_ci_lo -->, +0.012 <!-- claim: wall_alpha_sed_tableII_ci_hi -->]
whatever the wall does, and pooled with Table I they give -0.064 <!-- claim: wall_alpha_sed_pooled -->
[-0.42 <!-- claim: wall_alpha_sed_pooled_ci_lo -->, +0.08 <!-- claim: wall_alpha_sed_pooled_ci_hi -->], an interval 3.9 <!-- claim: wall_pooled_ci_narrowing --> times
too narrow for the evidence. Run 12, the sign-corrupted cell, is a Table II row: on the
pooled fit it reads -0.436 <!-- claim: wall_alpha_sed_with_run12 --> as printed and -0.067 <!-- claim: wall_alpha_sed_run12_sign_restored --> with the minus sign restored.

**In fluidisation the intercepts lie below `log V_0` on average, but not provably by `d/D`.** The
fluidisation α is a refit of the data Fig. 21 was drawn from. Through `log V_0` it is
2.16 <!-- claim: wall_alpha_flu_dD_below_005 --> below `d/D = 0.05` and 1.03 <!-- claim: wall_alpha_flu_dD_above_005 --> above it (rms 0.0338 <!-- claim: wall_flu_rms_split --> decades). One line
with an offset of 0.021 <!-- claim: wall_flu_offset_b --> decades and α = 0.85 <!-- claim: wall_flu_offset_alpha --> fits about as well (rms 0.0347 <!-- claim: wall_flu_rms_offset -->), and the
paper says only that its lines start at "approximately log V_0", so the split is no
evidence against the linear form. On the `d/D` range the two data sets share the slope is
steeper, +2.27 <!-- claim: wall_alpha_flu_common_range --> [+1.26 <!-- claim: wall_alpha_flu_common_ci_lo -->, +3.5 <!-- claim: wall_alpha_flu_common_ci_hi -->] through
`log V_0`, but with an offset (+3.09 <!-- claim: wall_flu_common_offset_alpha -->) its interval starts just below 1 (+0.94 <!-- claim: wall_flu_common_offset_ci_lo --> in this run), so 1 is not clearly excluded. Of the 12 <!-- claim: wall_paired_total --> particle/liquid pairs run in both columns,
12 <!-- claim: wall_paired_lower --> have the lower intercept in the narrow one, by 0.045 <!-- claim: wall_paired_const --> decades on average, and
that difference does not grow with `d/D`. On the 6 <!-- claim: wall_paired_resolvable --> pairs with the largest `d/D`
difference the slope is 0.79 <!-- claim: wall_paired_slope --> [0.47 <!-- claim: wall_paired_ci_lo -->, 1.34 <!-- claim: wall_paired_ci_hi -->], and a constant fits them as well
(rms 0.0231 <!-- claim: wall_paired_big_const_rms --> against 0.0236 <!-- claim: wall_paired_big_slope_rms --> decades).

**The wall term is not for other shapes.** On the six non-spherical particles of Table V
the `V_i` of eq. (41) is off by -24 <!-- claim: nonsph_cube_Vi_244_pct --> % and -32 <!-- claim: nonsph_cube_Vi_15_pct --> % for the steel cubes in the two
columns.

**The solids balance in the pymrm section cannot fail for almost any defect, and
the break table says so.** It stays at round-off, below 1e-12 <!-- claim: pymrm_solids_residual -->, for a wrong `n`, a wrong `V_0`,
an unstable CFL, a coarse grid, a flipped flux sign and a reversed upwind
direction; the only defect it catches is `nu = 1`. The check that *can* fail is
the L1 error against the exact shock, which converges with successive orders
within 0.8 <!-- claim: pymrm_order_min --> and 1.2 <!-- claim: pymrm_order_max --> and moves ×111 <!-- claim: brk_nu1_ratio --> for `nu = 1` and ×187 <!-- claim: brk_upwind_ratio --> for a reversed upwind
direction, but only ×1.5 <!-- claim: brk_n3_own_speed_ratio --> when `n` is changed and judged against its own shock speed.
**The solve tests the integration, not the physics.**

## What is not here

- **No experimental validation.** The data are the authors' measurements, but the
  correlation was fitted to them and there is no hold-out set. The only rows the
  authors exclude, those in oil R.O. I at high `d/D`, lie beyond the correlation's own `d/D`
  limit. The authors blame small glass spheres flocculating in oil, but 2 <!-- claim: oil_highdD_steel_rows --> of these rows
  are steel ball bearings, out by up to 27.1 <!-- claim: oil_highdD_steel_max_pct --> %, and lead shot in the same oils at
  `d/D ≤ 0.04` fits within 1.7 <!-- claim: oil_lowdD_max_pct --> %. There are 0 <!-- claim: nonoil_highdD_in_eq38_window --> non-oil rows above
  that limit in the eq. (38) window, so an effect of oil at high `d/D` is not excluded.
- **No claim about ε below about 10^-0.48.** The lowest printed abscissa tick on any
  figure is `log ε = -0.48` (Fig. 16), a printed axis label, not a digitised coordinate,
  and the points of that figure leave the straight line before they reach it.
- **No result resting on Table V's `d_s` column**, which is the one column of the
  paper that is illegible at 600 dpi in this scan.
- **No mixed-size or mixed-shape result.** The paper's own is a single figure with
  no tabulated numbers.
- **No claim that pymrm improves the correlation.** It does not. The solve
  integrates the flux the correlation becomes downstream, and the break table
  measures exactly how little that shows.
- **No verdict on eq. (37).** Its rows cannot separate the correlation from a
  constant in either direction; the page prints the three sensitivities that show
  why, and does *not* say eq. (37) is worse than a constant.
- **No verdict on a wall term in sedimentation, and no claim that the one in
  fluidisation equals `d/D`.**
- **No page range asserted from the document.** The reprint numbers the paper
  S82–S100 and `35–53` appears nowhere on it; the two `cite_data` lines in the
  notebook print the catalogue's range with a flag under each saying it was
  inherited, not read.

## Corrections

- 2026-12-22: said of the sedimentation wall coefficient that "each interval excludes
  the other law" and that the fit on Table I "still excludes +1". That holds only for a line forced
  through the calculated `V_0`. With one free offset the same rows give
  +0.93 <!-- claim: wall_tableI_offset_alpha -->, so Table I does not decide between eqs. (40) and (41).
- 2026-12-22: said that "the *linear form* of eq. (41) does not hold across the range it
  was fitted on". One line with an offset fits the fluidisation rows about as well as two
  coefficients (rms 0.0347 <!-- claim: wall_flu_rms_offset --> against 0.0338 <!-- claim: wall_flu_rms_split --> decades), so the linear form is not
  rejected. On the shared `d/D` range the interval of α with an offset starts just below 1
  (0.94 <!-- claim: wall_flu_common_offset_ci_lo --> in this run), so 1 is not clearly excluded there either.
- 2026-12-22: gave the paired wall test on "**6** of 10 pairs that can resolve it". There
  are 12 <!-- claim: wall_paired_total --> pairs: two Ballotini sizes in water were left out. A constant describes
  the pairs better than eq. (41).
- 2026-12-22: the bootstrap grouped particles of different size as one: three Ballotini sizes in water, three in glycerol-water and two lead shot sizes in oil R.O. I.
  Grouped by size, the row bootstrap of the residual correlations is 0.82 <!-- claim: resid_ci_width_ratio --> times as
  wide as the cluster bootstrap, not "0.75" times, and the fluidisation interval on the shared
  `d/D` range is [+1.26 <!-- claim: wall_alpha_flu_common_ci_lo -->, +3.5 <!-- claim: wall_alpha_flu_common_ci_hi -->], where "+1.20" and "+3.4" were given.
- 2026-12-22: said the rows the authors excluded were "the two oils at high `d/D`". They are
  the rows in oil R.O. I; the other oil has one lead shot row, below the limit, which fits.
- 2026-12-22: said "The extreme printed abscissa ticks read on any figure are `log ε = -0.38` and `-0.02` (Fig. 12)". Fig. 16 has a tick at `log ε = -0.48`.
- 2026-12-22: the notebook said the wall term of eq. (41) in a column with `d/D = 0.04` is "larger than the worst deviation of the correlation from its own data on this page". That compared a change in velocity with a deviation in `n`; in velocity the two are about equal.
- 2026-12-22: the code in the notebook's Reuse section built the settling flux on `V_0` also where it had just set `V_i` below `V_0`. It uses `V_i`.
- 2026-12-22: said the oil rows "are excluded for a reason that is **perfectly confounded** with
  the correlation's own stated `d/D` limit". The tables do speak on it: 2 <!-- claim: oil_highdD_steel_rows --> of the failing
  rows are steel, which glass flocculation does not cover.
- 2026-12-22: said of `u/u_t = ε^n` that "it is not what the paper writes". The paper
  prints `V_c = V_0 ε^4.65` on page S98 for viscous sedimentation at `d/D = 0`.
- 2026-12-22: the notebook advised "Do NOT drop the wall term in fluidisation". That holds for
  spheres. For the non-spherical particles of Table V the wall term makes `V_i` worse
  (rms 0.136 <!-- claim: nonsph_wall_rms_eq41 --> against 0.015 <!-- claim: nonsph_wall_rms_none --> decades).
- 2026-12-22: the notebook said eq. (42)'s x-axis "cannot be reconstructed from the
  paper". The nominal sizes in Table V reconstruct it, and with that `K` eq. (42) is out by
  4.1 <!-- claim: eq42_rms_pct_nominal_K --> % rms.
- 2026-11-02: said the transcription identities "locate five printed errors" and
  that the printed and recomputed `Re` "agree to better than 0.5 % everywhere
  except two rows named in section 1". The two differ by more than 0.5 % on 4 <!-- claim: Re_rows_above_half_pct --> fluidisation rows: the two Table III ballotini rows (water properties assumed), a Table IV
  ballotini row, and Table IV lead shot in oil, which is 3.80 <!-- claim: transcription_Re_max_pct --> % off and was
  not named. It is now listed with the other anomalies, which makes 6 <!-- claim: printed_errors_listed --> printed errors in the list: the `d/D` of Table I runs H, N and S, the lost
  minus sign of Table II run 12, the Table IV ballotini `V_0` cell, and that lead-shot row.
- 2026-11-02: said the five expressions cover "four Reynolds windows". There are
  5 <!-- claim: rz_windows --> windows: below 0.2, 0.2 to 1, 1 to 200, 200 to 500 and above 500.
- 2026-11-02: said the gap between eq. (37) and a constant on its five rows
  "reverses under all three sensitivities the page prints" ("under every
  sensitivity"). That overstated it: two of the three reverse it, and leave-one-out
  splits, the correlation being ahead in 2 <!-- claim: eq37_loo_rz_wins --> of the 5 <!-- claim: eq37_rows --> deletions and the constant in the rest.
- 2026-11-02: said the individual-row bootstrap "would have given intervals
  roughly half as wide" as the cluster bootstrap for the residual correlations.
  It gives 0.82 <!-- claim: resid_ci_width_ratio --> times the width on average.
- 2026-11-02: said Table II's usable rows carry "an identically zero residual" and
  that the intercept column agrees on "14 of them exactly". The 14 <!-- claim: wall_alpha_sed_tableII_zero_rows --> rows agree to the
  printed decimals of the intercept column, not exactly.
- 2026-11-02: said the solids balance is "exactly zero" for a wrong `n`, a wrong
  `V_0`, an unstable time step and a 25-cell grid. It is at round-off, not
  exactly zero for all of them: below 1e-12 <!-- claim: pymrm_solids_residual -->.
- 2026-11-02: gave the wall-coefficient bootstrap intervals from 2000
  resamples to two decimals, with upper ends +0.17 (Table I), +1.51
  (fluidisation) and +3.47 (common range). At 2000 resamples the second
  decimal moved with the random seed. From 200000 resamples the upper ends are
  +0.16 <!-- claim: wall_alpha_sed_tableI_ci_hi -->, +1.50
  <!-- claim: wall_alpha_flu_ci_hi --> and +3.5
  <!-- claim: wall_alpha_flu_common_ci_hi -->.

## Related

`A1.1` (Ergun, the fixed-bed end of the same ε(u) curve), `A1.6` (Wen and Yu ,
the minimum-fluidisation matching condition), `A1.7` (Geldart
, decides which fluidised-bed model applies at all), `A1.8` (fluidisation regime
map), `E1.1` (the two-phase theory, the gas-solid analogue).
