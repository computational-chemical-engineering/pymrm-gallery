# E1.4: Sit and Grace (1981), bubble interaction and interphase mass transfer

**Sit and Grace (1981) postulate that when two bubbles in a gas fluidised bed interact, the gas flowing through them (the throughflow) carries more tracer out, while diffusion at their surface hardly changes; their own Table 2 supports the first part, and the second only in its 93 μm row.** The table does not define its increase over a single bubble. Read as a ratio of coefficients, it is larger at the larger throughflow share in all six <!-- claim: r2_conc_T_min --> pairs of rows that can be ordered; the share is computed from their equations with a voidage and a bubble velocity that the page assumes. One factor for all rows, taken from the 390 μm row, gives 17 <!-- claim: r2_pred160_min --> to 25 <!-- claim: r2_pred160_max --> % for the 160 μm row, where 15 % is printed. In the 93 μm row diffusion is more than nine tenths of the computed coefficient, and the whole rises by only 3 to 8 %. Their factor of 1.8 <!-- claim: r6_factor --> gives back the total transfer in Table 1, but it was matched to such bubble pairs, so this is no independent test. For the 390 μm beads the throughflow term of their single-bubble equation alone is 1.05 <!-- claim: r3_kT_over_iso --> times the coefficient they print for an isolated bubble.

Source: Sit and Grace, *Chem. Eng. Sci.* **36**, 327-335 (1981),
[doi:10.1016/0009-2509(81)85012-9](https://doi.org/10.1016/0009-2509(81)85012-9). The paper splits
the single-bubble interphase coefficient into a throughflow term and a penetration term (its
eqns 1, 2), postulates that bubble interaction raises only the throughflow term, and derives
eqns (3), (4) for freely bubbling beds from that; it calls its explanation "semi-quantitative".
pymrm contributes one small solve (the penetration problem behind the diffusive term) and the
checks: `find_roots` inverts a plain numpy march of the tracer balance of a growing bubble,
`observed_orders` measures the ladders. Every quantity also has a closed form.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `model.py` | eqns (1), (2) as two terms, potential-flow surface renewal, the pymrm penetration solve and the tracer march |
| `test_model.py` | the solves against their closed forms, two check values and one stored claim |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/sit-grace-1981-printed-numbers.csv` | every number of the text and equations the page uses, as printed |
| `data/sit-grace-1981-table1.csv` | Table 1, the tracer accounting of a vertical pair, as printed |
| `data/sit-grace-1981-table2.csv` | Table 2, the five types of particles, as printed |
| `data/sit-grace-1981-fig4.csv` | Fig. 4, the front bubble's nose height in the approach period, digitised |
| `data/sit-grace-1981-fig9.csv` | Fig. 9, tracer concentration of the front, back and single bubble, digitised |
| `data/check_values.csv` | the page's functions at test conditions, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. The page loads one claim of
[E1.2](../E1.2-davidson-bubble/), the through-flow of a two-dimensional Davidson bubble.

## Things to know before reusing this

- The throughflow term of eqns (1), (2) is Murray's, 0.5 <!-- claim: r1_md_2d --> of
  Davidson's in two dimensions; a model that uses Davidson's throughflow and adds this
  paper's enhancement applies it to a different base.
- Neither the voidage at minimum fluidization nor the bubble velocity is tabulated for any
  row; every statement about Table 2 is made over a page bracket of both (the velocity read from
  Fig. 4 for the 390 μm beads lies above it). Over every corner,
  throughflow-only enhancement orders 6 <!-- claim: r2_conc_T_min --> of
  6 <!-- claim: r2_n_pairs --> decidable pairs as printed. A free two-part fit leaves the
  diffusive enhancement undecided: with Pereira's row its excess is between
  -0.033 <!-- claim: r2_fit4_b_min --> and 0.040 <!-- claim: r2_fit4_b_max -->, with an interval
  half-width of 0.071 <!-- claim: r2_fit4_bhw_min --> to 0.373 <!-- claim: r2_fit4_bhw_max -->; without
  that row it is between -0.416 <!-- claim: r2_fit3_b_min --> and -0.051 <!-- claim: r2_fit3_b_max -->,
  with its one-degree-of-freedom interval containing 0 at 472 <!-- claim: r2_fit3_b_ci0 --> of
  512 <!-- claim: r2_fit3_n --> corners. Taken by itself, Pereira's 93 μm row limits it: diffusion is more than nine tenths of its
  computed coefficient, so a rise of 3 to 8 % leaves at most 8.8 <!-- claim: r2_ED1_per_max_pct --> % for the diffusive
  term, unless the throughflow falls.
- At the paper's own conditions, eqn (1)'s throughflow term alone is
  1.0486 <!-- claim: r3_kT_over_iso --> times the isolated coefficient the paper prints, and
  1.029 <!-- claim: r3_kT_over_iso_hu_min --> times it with both printed values moved half a unit
  against the gap, so eqn (1) cannot give it (the whole of eqn (1) is
  1.28 <!-- claim: r3_K1_over_iso_min --> to 1.35 <!-- claim: r3_K1_over_iso_max --> times it, with the
  bubble velocity of a pair read from Fig. 4). The paper prints no error for `3.4`, and the page
  does not say whether eqn (1), the printed `11.2` or `3.4` is off.
- Table 1 implies K = 11.34 <!-- claim: r4_K_front --> cm/s
  (11.23 <!-- claim: r4_K_front_hu_min --> to 11.45 <!-- claim: r4_K_front_hu_max --> over half a unit
  of the printed volumes and products) for the front bubble in the approach period under the
  page's reading of the transfer surface, and 8.86 <!-- claim: r4_K_fig9 --> cm/s with the Fig. 9
  front curve in place of the C_B column: the printed `9.6` lies between the two, so Table 1 does
  not test it. Two of its cells disagree with their products by 6.5 <!-- claim: r4_hu_0.6_rear --> and
  23.8 <!-- claim: r4_hu_1.1_resultant --> rounding allowances, and the page does not decide
  which entry is right.
- Eqn (3)'s constant follows from the paper's enhancement and coalescing fraction within
  0.40 <!-- claim: r5_hu_eqn3 --> half units of its last digit. The paper reports that the
  1.8 <!-- claim: r6_factor --> gives a good match to the transfer of a vertical pair in the
  390 μm beads (p. 334, its ref. [14]), and the total of Table 1 comes back with it, which is no
  independent test: eqn (1) along the printed volumes of the pair gives 3.07 <!-- claim: r6_with_min --> to 3.43 <!-- claim: r6_with_max --> cm³ transferred
  in 0.8 <!-- claim: r6_span_s --> s with the factor on the throughflow term and
  2.16 <!-- claim: r6_without_min --> to 2.55 <!-- claim: r6_without_max --> cm³ without it, against
  3.16 <!-- claim: r6_printed_total --> cm³ printed. The total does not show which term is
  enhanced and, the 1.8 <!-- claim: r6_factor --> being matched to such pairs, is no independent test of it: a factor of
  3.0 <!-- claim: r6_ED_min --> to 7.1 <!-- claim: r6_ED_max --> on the diffusive
  term alone gives the printed total as well. The total at the end of Table 1 comes back, the transfer up to 0.6 s
  does not: there the march with the factor lies above the printed value and the march without it below. Up to 0.7 s both lie below it. The total uses the
  printed product of the last row, not the product of its printed volume and concentration. The coalescing fraction is a choice inside the
  paper's visual estimate of "30-60%" (p. 334); this page does not test it, and nothing here
  tests eqns (3), (4) against a freely bubbling bed.

## Corrections

- 2026-12-23: the page said of the paper's factor and the coalescing fraction that "those two inputs are not tested by any printed number". The paper reports a good match of that factor to the transfer of a vertical pair in the 390 μm beads, and the total of Table 1 comes back with it, which is no independent test: along its printed volumes eqn (1) transfers 3.07 <!-- claim: r6_with_min --> to 3.43 <!-- claim: r6_with_max --> cm³ in 0.8 <!-- claim: r6_span_s --> s with the 1.8 <!-- claim: r6_factor --> on the throughflow term and 2.16 <!-- claim: r6_without_min --> to 2.55 <!-- claim: r6_without_max --> cm³ without it, against 3.16 <!-- claim: r6_printed_total --> cm³ printed. The coalescing fraction is a choice inside the paper's visual estimate and is not tested.
- 2026-12-23: the page called Table 2, the 390 μm coefficients and Table 1 "three independent pieces of evidence". The 390 μm row of Table 2, the pair coefficients and Table 1 come from the same 390 μm experiments and are not independent; the paper gives further support (pp. 333 and 334) that the page does not test.
- 2026-12-23: the page said that the coefficients of the pair and of the isolated bubble are "fits the paper does not print the data for". The pair coefficients come from least-squares fitting (p. 330); the paper does not say to which data, and plots individual bubbles in its Figs. 5, 6, 8 and 10; the isolated coefficient is from its ref. [5].
- 2026-12-23: the page offered `tracer_march` "for any first-order exchange of a volume that grows in time". It serves a two-dimensional bubble of thickness `w` whose volume changes linearly in time; a spherical bubble has a different surface to volume ratio and needs its own rate.
- 2026-12-23: the page advised reading eqn (3) as "a constant to one significant figure resting on one pair and a visual estimate". The paper gives the constants of eqns (3) and (4) to a single significant figure as approximate; the factor on the throughflow term is matched to vertical pairs in one two-dimensional bed and the coalescing fraction comes from visual observation, neither a fit to a freely bubbling bed.
- 2026-12-23: the opening said the front bubble of a pair was found "transferring two to three times faster than an isolated bubble". That holds for the coefficient during the approach period; over the whole 0.8 <!-- claim: r6_span_s --> s the pair transfers 56 % <!-- claim: r3_enh_64 --> more than single bubbles.
- 2026-12-23: the page said of Table 2 read as a coefficient ratio that "this is the only reading under which eqns (1) to (4) predict it". The paper does not define the column; the amount transferred over the span is another possible reading.
- 2026-12-23: the page said that Fig. 4 "is the only velocity record printed". Fig. 2 prints a few nose heights of a vertical pair; the page takes the velocity of its pair from Fig. 4.
- 2026-12-23: the page said "To evaluate eqns (1) to (4) for another bed, call" `k_throughflow` and `k_diffusion`. They return the terms of eqns (1) and (2); eqns (3) and (4) need their own throughflow constants, times $U_{mf}$, added to `k_diffusion`.
- 2026-12-23: the page called `Penetration` a template for "any Higbie-type exposure problem". It serves one with a constant Dirichlet face when the domain is at least six times the square root of the scaled time.
- 2026-12-23: the page said that "the throughflow-only postulate predicts the increases in the order of" the throughflow share. That needs one and the same factor for every row; the paper uses one in its eqns (3) and (4), but does not say it of Table 2.
- 2026-12-23: the page called Table 2 "five studies". It lists five types of particles (p. 333), which are not five separate studies.
- 2026-12-23: the page named "bubble growth (Figs. 5 to 7, page `E1.3`)" and listed `E1.3` as a related page. No page `E1.3` exists.
- 2026-12-27: the opening said that Table 2 "leaves the second open". Its 93 μm row limits the rise of the diffusive term to 8.8 <!-- claim: r2_ED1_per_max_pct --> % when the increase is a ratio of coefficients and the throughflow does not fall. The opening also did not say that the factor of the 390 μm row gives more than the printed increase for the 160 μm row.
- 2026-12-27: the README said "Only the total at the end of Table 1 is compared". The page also compares the transfer up to 0.6 s, and there the march does not give the printed value.
- 2026-12-27: the docstring of `model.py` promised forms for eqns (3) and (4) that the file does not have, and called the tracer march a pymrm solve. It is plain numpy. The Reuse section did not say that `tracer_march` needs a dense phase without tracer.
