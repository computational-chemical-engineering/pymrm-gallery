# J4.3: Contois, does doubling the feed double the half-saturation constant?

**Contois's tables do not show it: with the printed nutrient concentrations and all the error
put in the growth rate, A rose by a factor of about 1.6 <!-- claim: A_ratio_pair2 --> when the feed doubled, in both of his pairs of chemostat cultures.** Contois (1959) concluded
that Monod's half-saturation constant A is proportional to the feed
concentration of the limiting nutrient, A = b S0, which makes the specific
growth rate R depend on population density P as well as on nutrient S,
R = u_m S/(B P + S), the law now called Contois kinetics. At the steady states of
one chemostat culture this law is Monod exactly, so they cannot separate the two;
a second feed concentration can. Refitted with one maximum rate per pair, both
pairs give more than the factor 1 of Monod's law. Whether the factor differs from
2 depends on the error model: the 95 % intervals reach 2.15 <!-- claim: w_fieller_hi_pair2 --> and
2.07 <!-- claim: w_fieller_hi_pair3 --> when the fit is weighted for a constant relative error in R,
and without weights one of them stops at 1.86 <!-- claim: A_ratio_fieller_hi_pair3 -->;
all of them take the nutrient concentrations as exact.

The page refits Contois's Tables 1-3, reproduces his four printed slopes, checks
his washout and Novick arguments and his batch example, and marches eq. (12) in a
pymrm chemostat checked against its closed form.

- **Structures:** `S1` (kinetics in a well-mixed vessel)
- **Reference:** Contois (1959), J. Gen. Microbiol. 21, 40-50, doi:10.1099/00221287-21-1-40
- **Runtime:** under a minute
- **Files:** `index.py` (the page, paired with `index.ipynb`), `model.py` (table
  checks, the pair test, R-space fits, closed forms, the march), `test_model.py`

## Agreement

The common-R_m fit, which is what the paper's Fig. 4 draws, reproduces the four
printed slopes within 1.8 % <!-- claim: m3_dev_maxabs -->, not exactly: only
1 <!-- claim: m3_slopes_rounding_to_printed_count --> of 4 slopes rounds to the printed value
(the individual determinations are not printed). Doubling the feed raised A by a factor of
1.587 <!-- claim: A_ratio_pair2 --> ± 0.156 <!-- claim: A_ratio_se_pair2 --> (standard error)
(pair 2, Fieller confidence interval 1.198 <!-- claim: A_ratio_fieller_lo_pair2 --> to
2.020 <!-- claim: A_ratio_fieller_hi_pair2 -->) and
1.563 <!-- claim: A_ratio_pair3 --> ± 0.106 <!-- claim: A_ratio_se_pair3 --> (pair 3,
1.344 <!-- claim: A_ratio_fieller_lo_pair3 --> to
1.860 <!-- claim: A_ratio_fieller_hi_pair3 -->): between 1 and 2, clear of 2 only in
pair 3 and there only without weights (1.25 <!-- claim: w_fieller_lo_pair3 --> to 2.07 <!-- claim: w_fieller_hi_pair3 --> when
weighted for a relative error in R, the error the paper states). In synthetic pairs with such an error and six
steady states per culture, spread from 0.95 to 0.2 of washout, the
weighted interval held the true ratio in 95 % <!-- claim: cover_weighted_min --> to 96 % <!-- claim: cover_weighted_max --> of the
sets, the unweighted one in 66 % <!-- claim: cover_unweighted_min -->. With R_m common to the pair, constant A is rejected at the five per cent level in
6 <!-- claim: monod_rejected_count --> of 6 tests (two pairs, three error treatments); with
one R_m per culture in 1 <!-- claim: monod_free_Rm_rejected_count --> of 2 pairs without weights (pair 2 p
0.56 <!-- claim: p_monod_free_Rm_pair2 -->, pair 3 p 0.034 <!-- claim: p_monod_free_Rm_pair3 -->),
where A = b S0 is rejected in 0 <!-- claim: contois8_free_Rm_rejected_count --> of 2. One printed R of pair 3 (3B row 4, 0.37)
is plotted at 0.35 in Fig. 2c and 0.36 in Fig. 4b; with 0.35 the unweighted interval reaches
2.03 <!-- claim: fieller_hi_pair3_fig2c --> and that pair 3 p is 0.11 <!-- claim: p_monod_free_Rm_pair3_fig2c -->.
One of pair 2 (2A row 2, 0.22) is plotted at 0.21 in Fig. 2b; with 0.21 the unweighted interval of pair 2
stops at 1.87 <!-- claim: fieller_hi_pair2_fig2b -->.
A = b S0 is rejected in 1 <!-- claim: contois9_rejected_count --> of 6 in the form of
eq. (9) (pair 3) and in 1 <!-- claim: contois10_rejected_count --> of 2 in the form of
eq. (10) that Fig. 5 draws (pair 2, p 0.041 <!-- claim: p_contois10_pooled_pair2 -->, and half a unit of one
printed R reverses both eq. (10) verdicts: 0.065 <!-- claim: p_contois10_pair2_halfunit -->; pair 3
0.039 <!-- claim: p_contois10_pair3_halfunit -->);
pair 2's eq. (9) p of 0.057 <!-- claim: p_contois9_vs_m3_pair2 --> becomes
0.033 <!-- claim: p_contois9_pair2_halfunit --> when one printed R moves by half a unit.
The scatter of R about the fit is 7.1 % <!-- claim: resid_sd_rel_pair2 --> and
4.9 % <!-- claim: resid_sd_rel_pair3 -->, against the replicate error the paper states.
Novick's intercept is 0.705 <!-- claim: novick_a_over_bS0low_pair2 --> and
0.776 <!-- claim: novick_a_over_bS0low_pair3 --> of b'S0 of the low-feed culture at the
point estimate, confidence ranges -0.02 <!-- claim: novick_lo_pair2 --> to
4.06 <!-- claim: novick_hi_pair2 --> and 0.16 <!-- claim: novick_lo_pair3 --> to
1.90 <!-- claim: novick_hi_pair3 -->: not shown to be small and, with weights for a
relative error in R, not shown to be real in either pair (the paper, p. 47, says its precision cannot decide whether a is real). With eq. (2)'s
Se in place of Table 3's measured column, pair 3 gives
3.76 <!-- claim: A_ratio_pair3_eq2_Se -->; with the 0.10 mM that 3B's analysis reads at R = 0 subtracted
as a background it gives 0.80 <!-- claim: A_ratio_pair3_blank -->, and constant A is not rejected (p
0.40 <!-- claim: p_monod_pair3_blank -->). The batch example of p. 49 takes
10.141 <!-- claim: batch_t_1e6_to_1e8_h --> h by the closed form ("c. 10 hr.").
The one transient the paper prints (Fig. 1, a step from D = 0.50 to 1.05 1/h) ends at a constant
density, as the paper claims, but falls faster than eq. (12) with eq. (2) allows: the points at 3.5 and 4.3 h read
1.15 and 0.54, by eye, where the lowest densities allowed are 1.34 <!-- claim: fig1_lowest_P_first --> and 0.86 <!-- claim: fig1_lowest_P_second -->. The
cause is not established.

## Corrections

- 2026-12-27: gave the factor of about 1.6 without its condition. The fits take the printed nutrient
  concentrations as exact and put all the error in the growth rate; an error in the nutrient concentration is in none of the intervals.
- 2026-12-27: the docstring of `march` said that the scheme conserves s + p to round-off from every start. That holds
  when s + p = 1 at the start, as on the page; from another start the sum has an error of first order in the time step.
- 2026-12-27: the advice on the A ratio did not say that the common R_m and the comparison with the feed ratio need
  equal maximum rates and equal yields.
- 2026-12-23: said of the chemostat march that "no data test it". Fig. 1 prints a measured step in dilution rate of a glucose-limited culture, and its
  density falls faster than eq. (12) with eq. (2) allows at 2 <!-- claim: fig1_points_below_limit --> of the 2 points read.
- 2026-12-23: advised to report the A ratio with the interval of the unweighted fit of 1/R. For a constant
  relative error in R that 95 % interval holds the true ratio in only 66 % <!-- claim: cover_unweighted_max --> of the
  synthetic pairs of R4 (the share depends on where the points lie); the fit needs the weights R^2.
