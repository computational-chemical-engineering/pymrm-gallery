# J4.3: Contois, does doubling the feed double the half-saturation constant?

Contois (1959) concluded from six chemostat cultures of *Aerobacter aerogenes* that
Monod's half-saturation constant A is proportional to the feed concentration,
A = b S0, which gives the density-dependent law R = u_m S/(B P + S). Within one
culture that law is Monod exactly; only a change of feed separates the two. The
page refits Contois's own Tables 1-3, reproduces his four printed slopes, measures
the A ratio of his two doubled-feed pairs on five routes, tests constant A and
proportional A against it, checks his washout and Novick arguments and his batch
example, and marches eq. (12) in a pymrm chemostat checked against its closed form.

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
pair 3. With R_m common to the pair, constant A is rejected at the five per cent level in
6 <!-- claim: monod_rejected_count --> of 6 tests (two pairs, three error treatments); with
one R_m per culture in 1 <!-- claim: monod_free_Rm_rejected_count --> of 2 pairs (pair 2 p
0.56 <!-- claim: p_monod_free_Rm_pair2 -->, pair 3 p 0.034 <!-- claim: p_monod_free_Rm_pair3 -->).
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
1.90 <!-- claim: novick_hi_pair3 -->: not shown to be small, and in pair 2 not shown to
be real (the paper, p. 47, says its precision cannot decide whether a is real). With eq. (2)'s
Se in place of Table 3's measured column, pair 3 gives
3.76 <!-- claim: A_ratio_pair3_eq2_Se -->. The batch example of p. 49 takes
10.141 <!-- claim: batch_t_1e6_to_1e8_h --> h by the closed form ("c. 10 hr.").
