# A3.5: Ranz-Marshall / Frössling

`Nu = 2.0 + 0.60 Re^(1/2) Pr^(1/3)` and its mass-transfer twin, from Ranz, W. E.
& Marshall, W. R., Jr., **"Evaporation from Drops", Parts I and II**, *Chemical
Engineering Progress* **48**(3) 141–146 and **48**(4) 173–180 (1952). Pre-DOI, no
DOI exists; both parts read from 400 dpi renders of the scans on disk.

- **Structures:** `S3` (pointwise algebra, plus a 1-D spherical BVP)
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (the stagnant sphere, the Stefan problem and their closed forms),
  tested by `test_model.py`. The analysis of the paper's tables, the ladders and
  the break table stay in the notebook.
- **Runtime:** about 15 s.

## What the page shows

The correlation contains four numbers with four different statuses, and the page
never mixes them:

| constant | status |
|---|---|
| `2.0` | **theoretical**: Part I eq. (7), derived from the stagnant spherical field. Fitted to nothing. |
| `0.60` | **fitted**, to Figure 6, that is, to Table 1 (Part II, folio 173). Tables 2, 3 and 4 and the literature data of Figure 12 were compared with it afterwards. |
| `1/2` on `Re` | **assumed**, from Frössling; Table 1's heat runs support it (0.4933 <!-- claim: t1_heat_Re_exponent_fitted --> when released with the intercept held at 2.0). |
| `1/3` on `Pr`/`Sc` | **assumed**, from Frössling; not tested by the transcribed tables. |

Ranz and Marshall fitted the 0.60 to one table only, runs on water drops of about 1 mm in room-temperature air at $N_{Re}$ up to
195, and took the 2.0 from theory. **On the hot-air runs of Tables 2 and 3, which were not in the fit, the correlation is on
average 6.8 <!-- claim: t2_heat_eq24_bias_pct --> ± 1.3 <!-- claim: t2_heat_eq24_bias_se_pct --> % and
6.4 <!-- claim: t3_eq21_bias_pct --> ± 3.2 <!-- claim: t3_eq21_bias_se_pct --> % high (standard errors)**; the first figure falls
to 3.4 <!-- claim: t2_bias_half_both_pct --> ± 1.2 <!-- claim: t2_bias_half_both_se_pct --> % if only half of the sensible-heat correction, the part that the authors say was realized,
is made in Tables 1 and 2 and the 0.60 is refitted. A straight line in $N_{Re}^{1/2}$ through the fitted table's heat-transfer
runs extrapolates to 2.06 <!-- claim: t1_heat_intercept_free --> ± 0.11 <!-- claim: t1_heat_intercept_ci95 --> at rest, as theory
says, but through its mass-transfer runs it extrapolates to 1.73 <!-- claim: t1_mass_intercept_free --> ±
0.19 <!-- claim: t1_mass_intercept_ci95 --> (95 % intervals). That deficit rests on the exponent 1/2: with the exponent free the
intercept is 1.68 <!-- claim: t1_mass_intercept_freeexp --> ± 0.86 <!-- claim: t1_mass_intercept_freeexp_ci95 -->, which does not
exclude 2.0. The benzene runs of Table 4 are curved on this axis, so their intercept,
2.05 <!-- claim: t4_benzene_intercept_free --> ± 0.27 <!-- claim: t4_benzene_intercept_ci95 --> with the exponent fixed and
0.73 <!-- claim: t4_benzene_intercept_freeexp --> ± 0.75 <!-- claim: t4_benzene_intercept_freeexp_ci95 --> with it free, is no
evidence for 2.0.

Intercepts at `Re = 0` with 95 % intervals from each fit's own residual scatter, the
exponent on `Re` held at 1/2 or free; `t = (intercept - 2.0)/SE` for the held exponent:

| set | runs | exponent 1/2 | t | exponent free |
|---|---|---|---|---|
| heat, water (Table 1) | 18 | 2.06 <!-- claim: t1_heat_intercept_free --> ± 0.11 <!-- claim: t1_heat_intercept_ci95 --> | +1.08 <!-- claim: heat_intercept_t --> | 2.13 <!-- claim: t1_heat_intercept_freeexp --> ± 0.33 <!-- claim: t1_heat_intercept_freeexp_ci95 --> |
| mass, water (Table 1) | 15 | 1.73 <!-- claim: t1_mass_intercept_free --> ± 0.19 <!-- claim: t1_mass_intercept_ci95 --> | -3.08 <!-- claim: mass_intercept_t_water --> | 1.68 <!-- claim: t1_mass_intercept_freeexp --> ± 0.86 <!-- claim: t1_mass_intercept_freeexp_ci95 --> |
| mass, benzene (Table 4) | 13 | 2.05 <!-- claim: t4_benzene_intercept_free --> ± 0.27 <!-- claim: t4_benzene_intercept_ci95 --> | +0.42 <!-- claim: mass_intercept_t_benzene --> | 0.73 <!-- claim: t4_benzene_intercept_freeexp --> ± 0.75 <!-- claim: t4_benzene_intercept_freeexp_ci95 --> |

The benzene value depends on the fitted form: the residuals of Table 4 are curved, and a
free exponent fits significantly better (F = 26.4 <!-- claim: t4_benzene_curvature_F -->, beyond
the 0.1 % point). The water runs fit about as well with the intercept held at 2.0 and an
exponent of 0.531 <!-- claim: t1_mass_Re_exponent_at_A2 --> ±
0.011 <!-- claim: t1_mass_Re_exponent_at_A2_se --> (standard error). Table 2's hot-air runs give
1.41 <!-- claim: t2_heat_intercept_free --> ± 0.28 <!-- claim: t2_heat_intercept_se --> (heat) and
1.57 <!-- claim: t2_mass_intercept_free --> ± 0.33 <!-- claim: t2_mass_intercept_se --> (mass; standard
errors, exponent 1/2), too uncertain to decide. The still-air row prints `N_Nu = 2.23` and
`N_Nu' = 1.79` where eqs. (21) and (22) both say 2.0, a ratio of
1.2458 <!-- claim: stillair_analogy_ratio --> where the correlation demands 1.

**The authors saw this.** Part II folio 173: "Data for mass transfer show a steeper slope
and a lower intercept, but the disagreement is always less than 10 per cent at a given
`N_Re`", with four possible causes: "(1) inaccurate values of diffusivity"; a surface not
at saturation; water vapour from the room air diffusing into the jet at low air rates; and
"(4) free convection may have been significant at low values of the air velocity".

**One factor on the diffusivity does not explain it, if heat and mass share the coefficient
0.60.** `N_Nu' ∝ 1/D_v`, so a wrong `D_v` shifts every run alike. The ratio of the apparent
`N_Nu` to `N_Nu'` is 1.042 <!-- claim: heat_mass_ratio_fast --> above `Re = 100` and
1.102 <!-- claim: heat_mass_ratio_slow --> in the runs with `Re` smaller than 20, where eqs.
(21) and (22) ask for a ratio that rises slightly with `Re` from 1 at rest. The still-air pair gives
1.2458 <!-- claim: stillair_analogy_ratio -->. In the water-drop temperatures of Table 5, too, the opposite of that rise "seemed to be true
although the trend was slight" (folio 175). Dividing `D_v` by the
1.155 <!-- claim: dv_factor_from_intercept --> that the intercept asks for puts the runs with
`Re > 100` 13.2 <!-- claim: mass_eq22_fast_bias_scaled_dv_pct --> % over eq. (22). Without
the runs below `Re = 20` the line still extrapolates to
1.72 <!-- claim: t1_mass_intercept_fast --> ± 0.29 <!-- claim: t1_mass_intercept_fast_ci95 --> (95 % interval);
that interval reaches 2.0, so this does not settle whether the slow runs explain the deficit.
The line hardly changes without the slow runs. That points away from the third and fourth cause,
which act at low air rates, but does not rule them out. Part I (folio 146) counts
the low still-air value among its reasons to prefer the authors' calculated `D_v` over
higher literature values; these runs do not contradict that preference, and they do not
confirm the value either.

**The Reynolds column confirms the stated reference temperature.** Part I (folio 146) says
"the physical properties of the transfer path were taken as those of dry air at the
arithmetic average temperature". The Reynolds column is over-determined by the columns
printed beside it, so the statement can be checked: leaving the reference temperature
`T_ref = T_a + w(T_d - T_a)` free, the residual is smallest at
`w` = 0.4996 <!-- claim: re_reference_temperature_weight --> (a root of the exact derivative), with
the fitted temperature exponent -1.765 <!-- claim: re_law_T_exponent --> on kinetic theory's -1.7.
Part II's average temperature for the still-air run agrees to
0.15 <!-- claim: stillair_film_minus_stated_K --> K, and the law predicts Table 3, which prints no
Reynolds column and so cannot enter the fit, to 0.82 <!-- claim: t3_heldout_rms_pct --> % rms
against 1.77 <!-- claim: t3_heldout_rms_pct_free_stream --> % at the free stream.

## Agreement

| Check | Result |
|---|---|
| eq. (24)'s `0.54` and eqs. (21)'s `0.60` | imply `Pr` = 0.729 <!-- claim: pr_air_implied_by_eq24 -->: a definition, not a check |
| Table 1's coefficient through that `Pr` | `K` = 0.6020 <!-- claim: t1_heat_K_recovered -->, +0.34 <!-- claim: t1_heat_K_recovered_dev_pct --> % on the printed `0.60` |
| Reynolds exponent released | 0.4933 <!-- claim: t1_heat_Re_exponent_fitted --> ± 0.0079 <!-- claim: t1_heat_Re_exponent_se --> against the assumed `1/2` |
| eq. (24) against Table 1 (in-sample) | 1.72 <!-- claim: t1_heat_eq24_rms_pct --> % rms against a best null of 39.8 <!-- claim: t1_heat_null_best_rms_pct --> % |
| eq. (24) against Table 2 (out of sample) | 7.8 <!-- claim: t2_heat_eq24_rms_pct --> % rms, mean bias +6.8 <!-- claim: t2_heat_eq24_bias_pct --> % ± 1.3 <!-- claim: t2_heat_eq24_bias_se_pct --> % |
| eq. (24) against Table 2 with half of the sensible-heat correction in Table 2 only | mean bias +1.8 <!-- claim: t2_bias_half_corr_pct --> % ± 1.2 <!-- claim: t2_bias_half_corr_se_pct --> |
| the same with half of the correction in Table 1 as well, the slope refitted there | mean bias +3.4 <!-- claim: t2_bias_half_both_pct --> % ± 1.2 <!-- claim: t2_bias_half_both_se_pct --> |
| Table 3's `N_Re` and eq. (24)'s `N_Nu` at the free stream instead of the film | lower by up to 28 <!-- claim: t3_freestream_worst_Re_pct --> % and 10 <!-- claim: t3_freestream_worst_Nu_pct --> % (rows of Tables 1, 2 and 4 that print a drop temperature: 13.5 <!-- claim: re_freestream_worst_Re_pct --> % and 5.0 <!-- claim: re_freestream_worst_Nu_pct --> %) |
| eq. (22) against Table 2's mass-transfer column | mean bias +6.7 <!-- claim: t2_mass_eq22_bias_pct --> % ± 1.6 <!-- claim: t2_mass_eq22_bias_se_pct --> |
| eq. (21) against Table 3 (out of sample) | 11.0 <!-- claim: t3_eq21_rms_pct --> % rms, 19.1 <!-- claim: t3_eq21_max_pct --> % worst, mean bias +6.4 <!-- claim: t3_eq21_bias_pct --> % ± 3.2 <!-- claim: t3_eq21_bias_se_pct --> % |
| Table 3 within-pair identities | inside each pair's printing allowance (worst 1.78 <!-- claim: t3_pair_abscissa_max_dev_pct --> % and 1.82 <!-- claim: t3_pair_nu_ratio_max_dev_pct --> %); eq. (21)'s within-run `N_Nu` ratio off by up to 21.9 <!-- claim: t3_pair_worst_nu_ratio_error_pct --> % |
| Table 4 run 11, settled by its ratio identity | `N_Nu'` in [9.73 <!-- claim: t4_run11_Nuprime_lower_bound -->, 10.06 <!-- claim: t4_run11_Nuprime_upper_bound -->], read 10.0; the ratios of runs 10-12 agree to 1.03 <!-- claim: t4_ratio_spread_runs_10_12_pct --> %, against 6.93 <!-- claim: t4_run11_alt_ratio_spread_pct --> % for the reading 10.6 |
| test No. 80 recomputed | 0.00042 <!-- claim: test80_printed_vs_recomputed_rel --> relative, inside half a unit of the printed last digit |
| pymrm sphere, the stagnant floor `2.0` | second order on nested geometric grids; Richardson limit below 1e-6 <!-- claim: pymrm_conduction_dev_from_2 --> from 2; a far field at ten radii shifts it by 11.1 <!-- claim: pymrm_conduction_b10_excess_pct --> % |
| pymrm no-flux cell of ten radii | 21.6 <!-- claim: nu_cell_b10_excess_pct --> % over 2 on the mean gas value; within 1e-5 <!-- claim: nu_cell_vs_closed_rel --> of its closed form |
| pymrm Stefan flow against its closed form | 0.000962 <!-- claim: stefan_pymrm_vs_closed_rel --> at 600 cells, first order; with orders 1 and 2 removed, below 1e-8 <!-- claim: stefan_extrap_vs_closed_rel --> |
| `p_f` as the arithmetic mean | 0.41 <!-- claim: pf_arith_dev_at_y020_pct --> % out at `y = 0.20`; the log mean is exact |

## What pymrm adds

The operators of the two linear spherical problems and the flux reads. The `2.0` of
eq. (7) becomes a computation. A fixed far-field value at ten radii shifts the 2 by
11.1 <!-- claim: pymrm_conduction_b10_excess_pct --> %. A dense spray needs its own cell model: with
no flux through the outer sphere and the driving force taken to the mean gas value, the
shift at ten radii is 21.6 <!-- claim: nu_cell_b10_excess_pct --> % for gas at rest. The Stefan solve
(diffusion plus the radial convection it drives, with the total flow a root of the flux
balance) shows which average for Part II's `p_f` makes the paper's mass-transfer accounting
exact for the isothermal stagnant film: the logarithmic mean. It does not show which one
the authors used. It also confirms the closed form that sizes the effect Ranz said in 1993
the papers had underplayed: +1 % on `Sh` at a surface mole fraction of
1.97 % <!-- claim: stefan_y_for_01pct --> and +10 % at
17.61 % <!-- claim: stefan_y_for_10pct -->; at the one per cent of water vapour that Part I
gives as the most (true for the room-temperature runs of Table 1, not for the hot-air runs) it is 0.50 <!-- claim: stefan_excess_at_y001_pct --> %. The fit/test
split and the reference-temperature check, which carry the page, are NumPy and owe pymrm
nothing.

## What this page does NOT do

- **It does not test the `1/3`.** Tables 1 to 3 are all heat transfer in air; Table 4
  changes the Schmidt number, but the papers print no diffusivity for benzene. Part II's
  own tests are graphical and are not digitised here: Figure 10 sets the benzene runs beside
  the line for water drops, and folio 174 calls the agreement "excellent"; Figure 12 adds
  Kramers's spheres in oil and in water.
- **It does not say which diffusivity of water vapour is right, or what causes the
  deficit.** It shows that one factor on `D_v`, with the coefficient 0.60 kept, does not fit all runs.
- **Nothing is digitised.** Figures 5, 12, 13 and 14 exist only as curves, so the
  free-convection exponent of eqs. (10) and (11) is never exercised. Table 6
  (ammonium nitrate drops) is not used: its calculated rates are "based on Equation (21),
  corrected for sensible heat and for the reduced vapor pressure of a saturated solution"
  (folio 176), the drop temperature is printed beside them, and the printed calculated and
  measured rates differ by a few per cent at most. Table 5 prints no transfer coefficient,
  but the authors read the trend of the heat-to-mass ratio from it (folio 175).
  Packed beds are `A3.4`.

## Corrections

- 2026-11-09: measured the water mass-transfer intercept against the replicate
  scatter, "so the last row is about 20 σ". The replicate pairs give the scatter of
  one run, not the uncertainty of an intercept extrapolated from a fit. The fit's
  own standard error is 0.0870 <!-- claim: t1_mass_intercept_se --> (15 runs, 13
  degrees of freedom), and the deficit is -3.08 <!-- claim: mass_intercept_t_water -->
  standard errors, beyond the two-sided 5 % point of Student's t. The water fit's
  residual scatter alone is 1.44 <!-- claim: t1_mass_fit_resid_rms_pct --> % rms.
- 2026-11-09: said of the authors' diffusivity that "the intercept says it is 1.117
  too large". The factor 1.117 <!-- claim: dv_used_over_dv_backed_out --> is the
  still-air row's `2.0/1.79`; the forced-convection intercept needs
  1.155 <!-- claim: dv_factor_from_intercept -->.

- 2026-12-22: said that the 0.60 was "fitted, to Figures 6, 7 and 9, which are Tables 1,
  2, 3 and 4" and that there is "no held-out set for the correlation anywhere in either
  part". Part II (folio 173) obtains eqs. (21) and (22) from Figure 6, which is Table 1;
  Tables 2, 3 and 4 were compared with them afterwards. Out of sample the correlation is
  6.8 <!-- claim: t2_heat_eq24_bias_pct --> % (Table 2) and 6.4 <!-- claim: t3_eq21_bias_pct --> %
  (Table 3) high on average, on the printed, corrected values.
- 2026-12-22: said that radiation, sensible heat of the feed and conduction along the
  capillary were removed as corrections. For the points on the correlation curve only the
  sensible-heat correction was made, and Part I (folio 146) calls it excessive: about half of
  it was actually realized.
- 2026-12-22: called benzene "the only second species in either part". It is the only one in
  the tables; Part II also plots aniline drops (Figure 11).
- 2026-12-22: called the 11.1 <!-- claim: pymrm_conduction_b10_excess_pct --> % shift of a far field at ten radii "the correction a dense
  spray needs". That number belongs to a fixed value at the outer sphere. For a closed cell,
  with the driving force to the mean gas value, it is 21.6 <!-- claim: nu_cell_b10_excess_pct --> %.
- 2026-12-22: said that the Stefan solve "settles which average Part II's `p_f` is". It shows
  which average makes the accounting exact, not which one the authors used.
- 2026-12-22: called the film temperature "A convention the papers never state for the
  tables." Part I (folio 146) states it, directly under eq. (16): the properties of the
  transfer path were taken as those of dry air at the arithmetic average temperature.
- 2026-12-22: said that "The tables decide against the diffusivity claim: heat and benzene
  land on 2.0." They do not: a low intercept asks for a lower `D_v`, which is the
  direction the authors argue; one factor on `D_v` does not fit all runs; the benzene
  intercept depends on the fitted form; and the water-vapour `D_v` rests on the same
  source as benzene's (Part II, reference 12).
- 2026-12-22: the title said "the only constant this paper tests is the 2.0". Table 1's
  heat-transfer runs also test the exponent 1/2 (0.4933 <!-- claim: t1_heat_Re_exponent_fitted --> when released with the intercept held at 2.0), and
  Tables 2 and 3 test the 0.60; the constant left untested here is the 1/3.
- 2026-12-26: said that the "calculated rates cannot be reproduced". Table 6 prints
  the drop temperature, so its calculated rates do not need Figure 14; they follow
  eq. (21) as the paper states (folio 176) and lie within a few per cent of the printed
  measured rates.
- 2026-12-26: said of the still-air pair that "the authors name free convection and water vapour in the air as possible" causes.
  For the high `N_Nu` the paper names free convection; for the low `N_Nu'` it gives the `D_v` that 2.0 would need, "a low
  value compared with other methods of determination" (folio 173). The water vapour from the room air is its third cause
  for low air rates in the jet (folio 173).
- 2026-12-26: said that the free-stream temperature moves `N_Re` "by up to 15.5 % on the paper's own rows". The ratio
  was inverted: the free stream lowers `N_Re` by up to 13.5 <!-- claim: re_freestream_worst_Re_pct --> %
  and eq. (24)'s `N_Nu` by up to 5.0 <!-- claim: re_freestream_worst_Nu_pct --> % in the rows of Tables 1, 2
  and 4 that print a drop temperature, and by up to 28 <!-- claim: t3_freestream_worst_Re_pct --> % and 10 <!-- claim: t3_freestream_worst_Nu_pct --> % in Table 3.
- 2026-12-26: said "the first figure falls to 1.8 ± 1.2 % with half of the sensible-heat correction". That
  changed Table 2 only, while the 0.60 was fitted to Table 1 with the whole correction. With half of it in both
  tables and the slope refitted the bias is 3.4 <!-- claim: t2_bias_half_both_pct --> % ± 1.2 <!-- claim: t2_bias_half_both_se_pct -->
  %. The authors kept the whole correction and say that the errors of that procedure tend to cancel (folio 146).
- 2026-12-26: said that the deficit "is not confined to the slow runs either" and that the causes that act at low air
  rates "do not explain it alone". Without the runs below `Re = 20` the
  intercept is 1.72 <!-- claim: t1_mass_intercept_fast --> ± 0.29 <!-- claim: t1_mass_intercept_fast_ci95 --> (95 %
  interval), which reaches 2.0: that points away from those causes, but does not rule them out.
- 2026-12-26: said "Expect roughly 10 % at high air temperature, on the high side". The 11.0 <!-- claim: t3_eq21_rms_pct --> %
  is an rms; the mean of Table 3 is 6.4 <!-- claim: t3_eq21_bias_pct --> % ± 3.2 <!-- claim: t3_eq21_bias_se_pct --> % high, with
  rows from under to over the correlation.
- 2026-12-26: called Table 5 "not used" because "it carries no transfer coefficient". The authors read the trend
  of the heat-to-mass ratio from it (folio 175), and the page now says so.
- 2026-12-26: said of the 1/3 that Part II's "own test of it is graphical, in Figure 12". Figure 10 also sets benzene runs beside
  the line for water drops, and folio 174 calls the agreement "excellent".
- 2026-12-26: gave the abscissa of Figure 12 as `N_Pr^(1/3) N_Re^(1/2)`. The figure prints `N_Pr^(2/3) N_Re` (folio 176).
- 2026-12-26: said that the datasets contain nothing that "depends on a figure reading or on this page's argument".
  The last digit of `N_Nu'` in Table 4 run 11 rests on the ratio argument of this page, and three `N_Nu'` cells of Table 1
  are left blank because of an ink blot on the scan.
- 2026-12-26: said that "no property of air, water or benzene is" imported from outside the two papers. The surface vapour fractions printed for Tables 1
  and 3 use the saturation pressure of water (an Antoine fit); no fit or score uses an outside property.

## Reading the sources

**No text layer at all** (`pdftotext` returns one byte per page on both parts), so
every digit came off a 400 dpi render (the files' native resolution; `pdfimages
-list` reports JPEG RGB tiles at 400 × 400 ppi, so rendering larger only
interpolates). Each numeric column was cropped on its own and magnified 2–8×, and
ambiguous glyphs were compared against unambiguous instances of both candidate
digits in the same column.

**Part I's page range, recorded both ways.** Part I's scan frames carry two folio
lines, one above the black edge of the leaf and one inside it at the foot, differing
by exactly two. Four of the six frames show both legibly (139/141, 140/142, 141/143,
144/146); on the fourth the upper line is cut off at the leaf edge and on the fifth
there is none, so those two pairs are inferred from the sequence rather than read.
Part II settles which belongs to the page: its first page has a blank top margin and
prints `Vol. 48, No. 4 | Chemical Engineering Progress | Page 173` at the **foot** of
the text block, so in this issue the folio is a footer and the upper line on a Part I
frame is the preceding leaf's footer caught in the same frame. Read that way Part I
is **141–146**, which is the universal citation and the one Ranz gives himself in
his 1993 ISI *Citation Classic*. All folios cited on the page are the ones printed
at the foot of the page the value appears on. Part II is 173–180 either way.

**Three unreadable cells and one digit settled by arithmetic**, both handled in the
open: an ink blot covers the `N_Nu'` entries of Table 1 runs 12–14, which are left
empty rather than guessed. Table 4 run 11's final glyph is degraded and the glyph's
counter position alone would suggest 10.6. It is settled instead by the table's own
arithmetic: both of Table 4's transfer numbers come from the same measured rate, so
their ratio depends only on the printed temperatures and pressure, and runs 10 and
12 (within 0.2 K, same pressure) bracket run 11's `N_Nu'`. With the first two glyphs
reading "10." and the last as wide as this column's round digits, the value is
**10.0**.

**Two files on disk are not this paper.**
`MISC-Ranz1993-citation-classic-commentary-CurrContents22.pdf` is a one-page 1993
reminiscence carrying none of the correlations, quoted once for Ranz's caveat on
radial convection, and `Charlesworth1960-evaporation-drops-dissolved-solids-AIChEJ6-9.pdf`
is a companion study on a different problem.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: all five datasets are committed CSVs in `data/`.
