# B2.1 : Voorhies' coking law

**In Voorhies' two tables of fixed-bed catalytic cracking, the carbon left on the catalyst after two
hours is nearly independent of how fast the oil is fed. Twice the feed rate changes it by at most
about 10 <!-- claim: feed_doubling_change_max_pct --> % (the farthest end of the 95 % intervals); a deposit that followed the oil passed
would grow by about 36 <!-- claim: feed_doubling_change_following_oil_pct --> % at the paper's own time exponent of 0.44 <!-- claim: n_eq2 -->.** With temperature
allowed for in each catalyst, the exponent of the feed rate is +0.095 <!-- claim: m_cat_natural_withT --> ± 0.020 <!-- claim: m_cat_natural_withT_se --> on the natural
catalyst (+0.038 <!-- claim: m_cat_natural_blockT --> ± 0.016 <!-- claim: m_cat_natural_blockT_se --> with the temperature slope between its block means) and
-0.029 <!-- claim: m_cat_synthetic_withT --> ± 0.027 <!-- claim: m_cat_synthetic_withT_se --> on the synthetic one for a gas oil over a twofold range (one standard error,
16 <!-- claim: n_rows_catalyst_min --> runs each), and -0.042 <!-- claim: m_cat_tableII_pooled --> ± 0.029 <!-- claim: m_cat_tableII_pooled_se --> for two pure compounds over a fourfold range (8 <!-- claim: n_rows_tableII --> runs).
With time the carbon grows as a power, with printed exponents of 0.41 <!-- claim: n_eq1 --> and 0.44 <!-- claim: n_eq2 --> in fixed beds and
0.38 <!-- claim: n_printed_min --> and 0.53 <!-- claim: n_printed_max --> in fluid cracking, which this page quotes and does not test. Two fixed-bed studies in
the paper differ by a factor 1.82 <!-- claim: A_campaign_gap_ratio --> in the deposit at the same nominal conditions, and the paper
does not say why, so fit both constants to your own unit, over the times you need.

**Catalog ID:** `B2.1` · **Section:** B · **Tier:** T0 · **Priority:** P1 ·
**Structures:** `S1` · **Data tier:** 2 (tables printed in the paper, the
author's own laboratory measurements)

Reproduces Alexis Voorhies, Jr., "Carbon Formation in Catalytic Cracking",
*Industrial & Engineering Chemistry* **37**(4) 318–322 (1945),
doi:10.1021/ie50424a010, the origin of $C_c = A\,\theta^n$, the empirical law
for coke on catalyst against time on stream. The paper's sharper,
non-obvious claim is the one this page tests: carbon on catalyst at a given
residence time is, "within limits, independent of the hydrocarbon feed rate".

Built from the 300 ppi CCITT-G4 scan; every numeral read from cropped
native-resolution renders at digit scale (the exponents $n$ and coefficients
$A$ *are* the case). **No figure was digitised**: Figs. 1, 3, 4, 5
are figure-only and out of scope, so the time exponent $n$ enters only as the
author's printed fit and is *never tested against data on this page* (Tables I
and II sit at a single $\theta$).

## What the page shows

- **"Independent of feed rate" quantified, with standard errors.** Across ten
  groups (eight Table-I temperature blocks, a 2-fold feed-rate span; cetane and
  Decalin in Table II, a 4-fold span) the feed-rate exponent of carbon on catalyst
  is $m_{cat}$ = -0.116 <!-- claim: m_cat_tableI_worst_block --> to
  +0.034 <!-- claim: m_cat_group_max -->, closer to 0 (the paper's claim) than to +1 (the throughput hypothesis) by a factor of
  9.6 <!-- claim: m_cat_closer_to_zero_ratio_min --> in the least favourable group, while the same rows put carbon on feed at $m_{feed}$ ≈ −1 (-0.95 <!-- claim: m_feed_group_max -->
  to -1.18 <!-- claim: m_feed_group_min -->). Pooled per table, with a separate
  intercept for every group: Table II gives -0.042 <!-- claim: m_cat_tableII_pooled -->
  ± 0.029 <!-- claim: m_cat_tableII_pooled_se -->; Table I gives -0.050 <!-- claim: m_cat_tableI_pooled -->
  ± 0.018 <!-- claim: m_cat_tableI_pooled_se -->, which is not exactly zero, and
  once a temperature coefficient inside the blocks is fitted for each catalyst (the
  temperature varies within a block and correlates with the feed rate) it is
  +0.095 <!-- claim: m_cat_natural_withT --> ± 0.020 <!-- claim: m_cat_natural_withT_se --> on the natural and
  -0.029 <!-- claim: m_cat_synthetic_withT --> ± 0.027 <!-- claim: m_cat_synthetic_withT_se --> on the synthetic catalyst. The paper's claim is at
  fixed temperature, so the second fit is its test. Every fit
  is tens of standard errors from +1 (the smallest distance, 35 <!-- claim: m_cat_pooled_from_one_se_min -->, is Table II's). A
  fairer competitor lets the deposit follow the oil passed with the paper's own time exponent,
  $C_c \propto (U\theta)^n$, so that $m_{cat} = n$ = 0.44 <!-- claim: n_eq2 -->; it is excluded by
  16 <!-- claim: m_cat_tableII_pooled_from_n_se --> standard errors on Table II and by
  19 <!-- claim: m_cat_tableI_withT_from_n_se --> on Table I with temperature (28 <!-- claim: m_cat_tableI_pooled_from_n_se -->
  without), and the least favourable group is closer to 0 than to it by a factor
  4.8 <!-- claim: m_cat_closer_to_zero_than_n_ratio_min -->. The standard
  error exceeds the rounding floor of the table in 8 <!-- claim: groups_se_exceeds_floor -->
  of the ten groups, so the floor is the resolution of the print, not the error bar of
  a slope. Verdict: a feed-rate exponent of at most about 0.14 <!-- claim: m_cat_ci95_abs_max --> in size (95 % intervals:
  -0.12 <!-- claim: m_cat_tableII_pooled_ci95_low --> to +0.03 <!-- claim: m_cat_tableII_pooled_ci95_high --> on Table II, and with temperature
  +0.05 <!-- claim: m_cat_natural_withT_ci95_low --> to +0.14 <!-- claim: m_cat_natural_withT_ci95_high --> on the natural and
  -0.09 <!-- claim: m_cat_synthetic_withT_ci95_low --> to +0.03 <!-- claim: m_cat_synthetic_withT_ci95_high --> on the synthetic catalyst of Table I), incompatible with
  +1, and not "proved exactly zero". The pooled Table I value with temperature, +0.022 <!-- claim: m_cat_tableI_withT --> ± 0.022 <!-- claim: m_cat_tableI_withT_se -->,
  lies between the values of two catalysts that differ by 3.7 <!-- claim: m_cat_catalyst_gap_over_se --> standard errors. The value of the natural catalyst depends on the
  temperature coefficient: with the slope between its four block means it is
  +0.038 <!-- claim: m_cat_natural_blockT --> ± 0.016 <!-- claim: m_cat_natural_blockT_se -->.
- **The two carbon columns are one measurement, so each table carries one
  test, not two.** The implied oil-to-catalyst density ratio
  $C_c/(C_f\,U\,\theta/60)$ is constant within every group to a worst-group CV of
  2.9 <!-- claim: WU_within_group_cv_max_pct --> %, at the 2-significant-figure rounding floor
  (a half-digit allowance of up to 5.9 <!-- claim: WU_half_digit_allowance_max_pct --> %
  in the worst row from the two carbon cells alone; the rounding of the feed rate adds more), consistent with both columns being computed from the single printed
  carbon determination (combustion of the discharged catalyst). The identity doubles as
  a coarse transcription check on the feed rate and the carbon columns, recovers a ratio the paper never prints for these units
  (per-system means 0.86 <!-- claim: WU_implied_cetane --> to 1.09 <!-- claim: WU_implied_synthetic -->,
  not the value printed for another fixed-bed study in the paper, that of eqs. (2) to (5)), and surfaces a drift of that
  ratio across the temperature blocks of 7.9 <!-- claim: WU_block_drift_natural_pct --> %
  (natural) and 8.7 <!-- claim: WU_block_drift_synthetic_pct --> % (synthetic), 4.6 <!-- claim: WU_block_drift_natural_over_se -->
  and 9.1 <!-- claim: WU_block_drift_synthetic_over_se --> standard errors of the within-block
  scatter (block means of four rows each, about six degrees of freedom). One candidate cause is the basis of the per cent: if
  $C_c$ is per cent of the coked catalyst, putting it on the clean catalyst reduces the drift to
  1.1 <!-- claim: WU_block_drift_synthetic_clean_basis_pct --> % (1.2 <!-- claim: WU_block_drift_synthetic_clean_basis_over_se --> standard errors) for the synthetic and 4.2 <!-- claim: WU_block_drift_natural_clean_basis_pct --> % (2.4 <!-- claim: WU_block_drift_natural_clean_basis_over_se -->) for the natural catalyst;
  the paper does not state the basis.
- **The printed algebra chain (2)+(3)+(4)→(5), by two routes with independent
  solvers** (symbolic isolation in exact rationals; the same isolation root-found
  with `pymrm.checks.find_roots` on the physical range of a conversion and fitted by
  least squares): the conversion is 95.7145 <!-- claim: eq5_coeff_symbolic --> divided by U to the power 0.34130 <!-- claim: eq5_expU_symbolic --> and by θ to the power 0.19113 <!-- claim: eq5_expTheta_symbolic -->,
  printed as "96 / 0.34 / 0.19", every printed digit the correct rounding. The routes agree
  to below 1e-9 <!-- claim: eq5_route_gap_max -->. None of the six <!-- claim: eq5_misreadings_total -->
  leading-digit, transposed-glyph or exponent-scale misreadings tried rounds to the printed
  triple; the last digits are within the printed rounding (6 <!-- claim: eq5_last_digit_alternatives_matching -->
  of the 10 <!-- claim: eq5_last_digit_alternatives_total --> last-digit ±1 alternatives still round to it)
  and rest on the digit-scale crops, which were read independently twice, at transcription and
  at verification, in agreement. Bonus exact object: the chain implies instantaneous
  conversion = 0.809 <!-- claim: inst_over_avg_conversion --> × the period average wherever eq. (5) holds; at very short times eq. (5) gives more than 100 %, so it is not to be used there.
- **"Doubles per 190–200 °F" measured per catalyst, with standard errors** (goodness of fit,
  the claim was derived from Table I): natural 205.6 <!-- claim: doubling_dT_natural_F -->
  ± 7.1 <!-- claim: doubling_dT_natural_se_F --> °F (on its four block means 205.4 <!-- claim: doubling_dT_natural_blockmean_F --> ± 13.7 <!-- claim: doubling_dT_natural_blockmean_se_F --> °F; its rows also reject the straight line, quadratic term +2.5 <!-- claim: doubling_quadratic_t_natural --> standard errors), which is 0.8 <!-- claim: doubling_natural_vs_band_high_se -->
  standard errors from the band's upper end, so Table I does not contradict the band for the
  natural catalyst; synthetic 175.8 <!-- claim: doubling_dT_synthetic_F -->
  ± 4.8 <!-- claim: doubling_dT_synthetic_se_F --> °F, -3.0 <!-- claim: doubling_synthetic_vs_band_low_se -->
  standard errors from the band's lower end (negative: below it) on a straight line through its rows, which the rows reject (quadratic term -3.6 <!-- claim: doubling_quadratic_t_synthetic --> standard errors); on its four block means it is -1.5 <!-- claim: doubling_synthetic_vs_band_low_blockmean_se --> standard errors (2 degrees of freedom), and -4.4 <!-- claim: doubling_synthetic_vs_band_blockmean_clean_basis_se --> if the printed per cent is of the coked catalyst, which would put it below the band. The two
  catalysts differ by 29.8 <!-- claim: doubling_dT_split_F --> °F, 3.5 <!-- claim: doubling_dT_split_over_se -->
  standard errors of the difference on the 16 rows and 1.8 <!-- claim: doubling_dT_split_over_se_blockmean -->
  on the four block means each. A two-point route on the extreme blocks gives
  208.3 <!-- claim: doubling_dT_natural_twopoint_F --> and 174.0 <!-- claim: doubling_dT_synthetic_twopoint_F -->
  °F from the same rows.
- **A printed factor-2 defect settled from the paper's own two lines**: the
  Nomenclature's "$K$ = constant $(= A^2)$" is inconsistent with eq. (8),
  integration gives $K = A^2/2$ (symbolically, and by ODE integration, which
  overshoots `A theta^0.5` by exactly $\sqrt2$ = 1.4142 <!-- claim: K_printed_numeric_overshoot --> with the
  printed $K$). Consequence-free in the paper ($K$ appears nowhere else); reported, never repaired.
- **The two campaigns differ by a factor 1.82 <!-- claim: A_campaign_gap_ratio --> in the deposit at the two-hour period; they cannot
  show which constant moved**: eq. (2) against Table I, for an East Texas gas oil in both, the same catalyst type and nominal conditions. Table I has
  one residence time, so for its unit the gap can be put in $A$ (with $n$ kept) or in $n$, which would then be
  0.56 <!-- claim: n_campaign_if_A_kept --> (with $A$ kept). The catalysts seem to differ too: the density implied by the paper's
  own mass balance differs by a factor 1.58 <!-- claim: catalyst_density_ratio_campaigns --> with the per cent as printed. The page reads
  the printed per cent as per cent of the clean catalyst; if that of Table I is of the coked catalyst, this factor becomes
  1.41 <!-- claim: catalyst_density_ratio_clean_basis --> and the gap between the deposits 2.01 <!-- claim: campaign_gap_clean_basis -->. The four printed exponents
  lie in 0.38 <!-- claim: n_printed_min --> to 0.53 <!-- claim: n_printed_max -->, exactly the range Froment
  & Bischoff quote, reconciled against `B2.2`'s transcription in the notebook. The four correlations span a factor
  3.6 <!-- claim: A_span_factor --> at one minute, the ratio of the printed $A$, and 2.0 <!-- claim: correlation_span_120min --> at two hours, both partly by extrapolation beyond the times each was fitted on.
- **The "faulty point" remark made quantitative** (labelled inference): the printed
  "36 % to 41 %" pair is the measured conversion and the one eq. (5) predicts for the flagged run
  (41.4 <!-- claim: faulty_point_eq5_V_pct --> % when recomputed). Eq. (3) at the predicted conversion gives the carbon yield the
  correlations predict, 1.89 <!-- claim: faulty_point_implied_Cf_wtpct --> wt %, a factor
  1.46 <!-- claim: faulty_point_excess_ratio --> above eq. (3) at the measured conversion. It is not the measured yield, which
  the paper plots in Fig. 3.

## Fit vs test

Nothing on this page fits a model: the least-squares fits (feed-rate exponents,
temperature coefficients, the power-law form of the numeric route) are the statistics of
the comparisons, each stated where it is made in the notebook. The slope and
doubling tests are consistency checks of the paper's printed claims against the paper's
own printed tables (the doubling claim is a goodness-of-fit check, Fig. 2 was drawn from
Table I); the eq.-(5) and eq.-(8) work is reproduction of printed algebra; eqs. (1), (2), (3),
(6), (7) are the author's fits to figure-only data, transcribed and never refit. The same
labels appear in the notebook, `meta.yaml`, and the data sidecars.

## Corrections

- 2026-11-04: "The printed band is a fair pooled summary and sits outside its own table's support for either catalyst individually" was wrong for the natural catalyst. Its interval, 205.6 <!-- claim: doubling_dT_natural_F --> ± 7.1 <!-- claim: doubling_dT_natural_se_F --> °F, is 0.8 <!-- claim: doubling_natural_vs_band_high_se --> standard errors from the band's upper end; the natural catalyst is also inside on its four block means, 0.4 <!-- claim: doubling_natural_vs_band_blockmean_se --> standard errors from the upper end. The synthetic catalyst is -3.0 <!-- claim: doubling_synthetic_vs_band_low_se --> standard errors from the band's lower end on a straight line through its rows, which the rows reject (quadratic term -3.6 <!-- claim: doubling_quadratic_t_synthetic --> standard errors), and -1.5 <!-- claim: doubling_synthetic_vs_band_low_blockmean_se --> on its four block means (2 degrees of freedom), so the tables do not show it outside the band either.
- 2026-11-04: "the floors ARE the verdict's error bar" was wrong: the rounding floor bounds the print only, and the standard error of the slope exceeds it in 8 <!-- claim: groups_se_exceeds_floor --> of the ten groups.
- 2026-11-04: "The implied-$W/U$ temperature drift (~5–8 % down across blocks) is unexplained." understated the drift: it is 7.9 <!-- claim: WU_block_drift_natural_pct --> % for the natural and 8.7 <!-- claim: WU_block_drift_synthetic_pct --> % for the synthetic catalyst.
- 2026-12-22: "**$A$ is local, $n$ is portable, measured from the paper's own two campaigns**" was wrong. The campaigns differ by a factor 1.82 <!-- claim: A_campaign_gap_ratio --> in the deposit at one residence time, which cannot be assigned to $A$ or to $n$.
- 2026-12-22: "the doubling claim with standard errors that show it holds for the natural catalyst and not for the synthetic one" was wrong for the synthetic catalyst: it is -1.5 <!-- claim: doubling_synthetic_vs_band_low_blockmean_se --> standard errors from the band's lower end on its four block means, so Table I, with the per cent as printed, contradicts the band for neither catalyst. Read as per cent of the coked catalyst, the synthetic one is -4.4 <!-- claim: doubling_synthetic_vs_band_blockmean_clean_basis_se --> standard errors away, below the band.
- 2026-12-22: "not the value printed for the fluid-derivation unit" was wrong: the printed density ratio belongs to another fixed-bed study in the paper, that of eqs. (2) to (5), and not to fluid cracking.
- 2026-12-22: "implies that the run's measured carbon on feed was" was wrong: 1.89 <!-- claim: faulty_point_implied_Cf_wtpct --> wt % is the carbon yield the correlations predict for the flagged run at the conversion eq. (5) predicts, not a measurement.
- 2026-12-22: "a feed-rate exponent of a few hundredths at most" was too narrow: the 95 % intervals reach -0.12 <!-- claim: m_cat_tableII_pooled_ci95_low --> on Table II and +0.07 <!-- claim: m_cat_tableI_withT_ci95_high --> on Table I with temperature.
- 2026-12-22: "only the unit and the catalyst batch differ" was wrong: the carbon was also measured differently, the implied catalyst densities differ, and the paper does not say whether the oil or the unit was the same.
- 2026-12-22: "a quantitative $n = 0.5$ does not" was wrong: the printed exponents carry no error bars, so they do not exclude it.
- 2026-12-26: "indistinguishable from 0 once temperature is accounted for" was wrong for the natural catalyst. With temperature allowed for, its feed-rate exponent is +0.095 <!-- claim: m_cat_natural_withT --> ± 0.020 <!-- claim: m_cat_natural_withT_se -->, and its 95 % interval reaches +0.14 <!-- claim: m_cat_natural_withT_ci95_high -->; only the synthetic catalyst, -0.029 <!-- claim: m_cat_synthetic_withT --> ± 0.027 <!-- claim: m_cat_synthetic_withT_se -->, cannot be told from 0. The pooled Table I value, +0.022 <!-- claim: m_cat_tableI_withT --> ± 0.022 <!-- claim: m_cat_tableI_withT_se -->, lies between the values of two catalysts that differ. With the temperature slope between its block means the natural catalyst has +0.038 <!-- claim: m_cat_natural_blockT --> ± 0.016 <!-- claim: m_cat_natural_blockT_se -->.
- 2026-12-26: "at most about a tenth in size" was too narrow: the largest end of the 95 % intervals is +0.14 <!-- claim: m_cat_ci95_abs_max -->.
- 2026-12-26: "The identity doubles as a per-row transcription guard" was wrong. It sees the feed rate and the two carbon columns coarsely, not the temperature, and a misread last digit of a carbon cell usually stays inside the scatter of its block.
- 2026-12-26: "re-verifies the transcription automatically if you edit them" was wrong: most edited cells do not stop the run, and a wrong temperature or a wrong last digit of a carbon value is usually not seen. The advice is to read the printed ratios and each changed cell again in the paper.
- 2026-12-26: "the empirical law every time-on-stream deactivation model descends from" was wrong. The page showed no such descent, and the Froment-Bischoff model of `B2.2` computes the carbon from reaction rates and makes the activity a function of it.
- 2026-12-26: "the sharpest printed test of the claim" was wrong for Table II: its standard error, 0.029 <!-- claim: m_cat_tableII_pooled_se -->, is the larger of the two tables, and the claim that no other range of the paper is as wide was wrong too, because Fig. 1 also covers a fourfold range.
- 2026-12-26: "The paper's fixed-bed material comes from two distinct experimental campaigns" was wrong. The paper has West Texas gas oil on natural catalyst (Fig. 1), East Texas gas oil on synthetic catalyst (Fig. 1), Table I, Table II and a semiplant unit with four beds.
- 2026-12-26: "The five fitted $(A,n)$ pairs" was wrong: the paper prints four, eqs. (1), (2), (6) and (7).
- 2026-12-26: "the Jr. the catalogue omits is carried here" was wrong: the catalogue prints "Voorhies, A. Jr.". The remark that "pressure was not a variable in the data presented here" is on p. 318, not p. 319.
- 2026-12-26: "The implied catalyst-to-oil ratio" was wrong. $C_c/(C_f\,U\,\theta/60)$ is the oil-to-catalyst density ratio $D_o/D_c$ of eq. (4); the paper's catalyst-to-oil weight ratio is $C_f/C_c$ and falls as the feed rate rises.
- 2026-12-26: The half-digit allowance of up to 5.9 <!-- claim: WU_half_digit_allowance_max_pct --> % in the worst row left out the feed rate, which is printed with one decimal and adds to the allowance of every row, and "mildly disfavours the synthetic 1.1" was too strong: a printed feed rate stands for a range, and the identity does not speak against the printed value.
- 2026-12-26: "so the table does not contradict the band for it" rested on a standard error that is too small for the natural catalyst: its rows reject the straight line too (quadratic term +2.5 <!-- claim: doubling_quadratic_t_natural --> standard errors), and on its four block means the interval is 205.4 <!-- claim: doubling_dT_natural_blockmean_F --> ± 13.7 <!-- claim: doubling_dT_natural_blockmean_se_F --> °F, 0.4 <!-- claim: doubling_natural_vs_band_blockmean_se --> standard errors from the band's upper end, so the band is still not contradicted.
- 2026-12-26: "× the period average, everywhere" was wrong: eq. (5) gives more than 100 % at very short times, so it is not to be used there.

## Files

- `index.py`, `index.ipynb`: the page, as a jupytext pair; edit `index.py`. Runs in
  about 12 seconds.
- `data/voorhies-1945-tableI.csv`, `-tableII.csv`: the two printed tables,
  with their source and the glyph notes (the two `1.1` v/v/hr readings)
  in the sidecars.
- `data/voorhies-1945-printed-constants.csv`: every printed constant and
  quantitative claim that this page uses, with locations.
- `agreement.json`: every number the page states, written by its Claims cell and
  checked by CI; every claim is failed by at least one row of the break table, or is
  named structural there.
- `meta.yaml`: page metadata, validated against `models.yaml`.

Cross-page: loads `froment-bischoff-1961-printed-claims.csv` from `B2.2` only
to reconcile the quoted exponent range (checked equal to this page's min and max;
no number from that file reaches any reported result).
