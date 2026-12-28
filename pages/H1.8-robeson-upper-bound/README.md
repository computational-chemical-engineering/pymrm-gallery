# H1.8: The Robeson upper bound, revisited

From Robeson, L. M., *The upper bound revisited*, *J. Membr. Sci.* **320**(1–2)
390–400 (2008),
[doi:10.1016/j.memsci.2008.04.030](https://doi.org/10.1016/j.memsci.2008.04.030).
The prior bounds are read from this paper's restatement of Robeson (1991) and
Robeson et al. (1994). The digits of the nine 1991 pairs were compared with
machine-read text of that paper; the 1994 paper was not consulted.

**Robeson's 2008 upper bound, the line $P = k\alpha^n$ above which almost no
homogeneous polymer membrane lies in a plot of selectivity against permeability,
can be compared with his earlier one for nine gas pairs. Between the two printed
lines, most of the rise in permeability at fixed selectivity sits in the front factor $k$
(median share 0.98 <!-- claim: front_factor_share_median --> at the geometric mean of each
pair's tabulated selectivities), but the share depends on where it is read (for H2/CO2 it is
0.56 <!-- claim: v2_kshare_h2co2_13a --> at one selectivity of his own Table 13 and
1.39 <!-- claim: h2co2_share_gm --> at that mean) and on how the line is drawn (the median is
0.43 <!-- claim: envelope_implied_share_median --> when this page replaces his 2008 line by one
that just covers his tabulated points). The three helium pairs he calls "significant" come out on top when the gain is
measured in selectivity at fixed permeability, a test that does not single out
one measure. For H2/CO2 the two lines cross, at $\alpha =$
37.5 <!-- claim: h2co2_crossing_alpha --> on the Table 12 constants, so above
that selectivity the 2008 line is the lower one. The line is a dated reference
drawn by eye, not a limit: 19 <!-- claim: points_above_present_bound --> of the
117 <!-- claim: points_total --> data points he tabulates close to his lines, for
eleven gas pairs, lie above them.**

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the edited source, paired with `index.ipynb` (jupytext percent format) |
| `index.ipynb` | the page; runs in about 10 s |
| `model.py` | `P_bound`, `alpha_bound`, `excursion` and `envelope_fit`, the reusable functions |
| `test_model.py` | import, the round trip and sign convention, one stored claim via `load_claims` |
| `data/robeson-2008-table12-upper-bounds.csv` | Table 12, prior and present (k, n), `NA` structure kept |
| `data/robeson-2008-near-bound-points.csv` | Tables 1–11, the near-bound points |
| `data/robeson-2008-table13-knudsen-transition.csv` | Tables 13a/13b |
| `data/robeson-2008-printed-claims.csv` | the prose claims tested, verbatim |
| `data/robeson-1991-prior-bounds-text.csv` | k and n of nine pairs from the machine-read 1991 text |
| `data/robeson-2008-fig10-circles.csv` | five circles of Fig. 10, read by eye |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Every numeric cell of the 2008 tables was read twice, from the born-digital text layer and from
digit-scale crops of 300 dpi renders: 382 <!-- claim: cells_total --> cells,
no disagreement. No figure was digitised as a data set; five circles of Fig. 10
were read by eye.

## What the page is

A correlation audit of $P_i = k\,\alpha_{ij}^{\,n}$. There is no PDE, no grid
and no pymrm call in it; `structures` and `pymrm_api` are empty, deliberately.
Robeson's $(k,n)$ are not a fit: the line is drawn *"by eye"*, so nothing here
is a goodness-of-fit statement, and nothing is validation against measurement.

## The results

**Nine, not thirteen.** Only 9 <!-- claim: pairs_comparable --> of Table 12's
13 <!-- claim: pairs_in_table12 --> pairs have both a prior and a present
bound, and the paper's Conclusions classify exactly those nine.

**"Primarily the front factor" needs a reference.** $\Delta\log k$ is the
shift at $\alpha = 1$, where the membrane does not separate; that selectivity
lies inside the tabulated range of 5 <!-- claim: pairs_alpha1_inside_range -->
of the nine pairs and below every point of the others. At each pair's own
geometric-mean selectivity the front-factor share has median
0.98 <!-- claim: front_factor_share_median -->, range
0.59 <!-- claim: front_factor_share_min --> to
1.39 <!-- claim: front_factor_share_max -->; on the four references Robeson's
own Table 13 supplies it runs 0.5647 <!-- claim: v2_kshare_min --> to
1.0334 <!-- claim: v2_kshare_max -->. The two lines are near-parallel for
6 <!-- claim: pairs_near_parallel --> pairs and not for H2/N2
(0.34 <!-- claim: h2n2_spread_over_shift -->), H2/CH4
(0.93 <!-- claim: h2ch4_spread_over_shift -->) and H2/CO2
(2.05 <!-- claim: h2co2_spread_over_shift -->).

**Say which gain you rank by.** The selectivity gain at fixed permeability puts
the paper's three "significant" pairs on top
(3 <!-- claim: dlogA_top3_hits --> of 3), with a third-to-fourth gap of
0.011 <!-- claim: dlogA_gap_min_over_eval_points --> to
0.111 <!-- claim: dlogA_gap_third_to_fourth --> decades depending on where it
is evaluated; $\Delta\log k$ gets 2 <!-- claim: dlogk_top3_hits --> of 3. It
does not reproduce the rest: H2/CO2, the only pair the Conclusions call "minor", comes between
place 4 <!-- claim: h2co2_dlogA_rank_first --> and place
9 <!-- claim: h2co2_dlogA_rank_last --> of the nine. The distance between the
lines at right angles in the log-log plot (equal scales on both axes) gives the same top three
(3 <!-- claim: perp_top3_hits_min --> of 3, gap
0.085 <!-- claim: perp_gap_min --> to 0.125 <!-- claim: perp_gap_max -->
decades), so the test does not show which measure Robeson used. The choice
matters in use: He/H2 gained a factor 67 <!-- claim: permeability_gain_heh2 -->
in permeability and 2.35 <!-- claim: alpha_gain_heh2 --> in selectivity (each at
the mean of its tabulated points).

**The H2/CO2 bounds cross**, as Robeson's Fig. 10 shows and his text does not
mention. On the Table 12 constants they cross at $\alpha^\star =$
37.47 <!-- claim: h2co2_crossing_alpha -->; with this page's covering line in
place of the printed 2008 line, at
17.9 <!-- claim: h2co2_crossing_alpha_covering_line -->. At the largest $\alpha$
of Table 10 (100.9 <!-- claim: h2co2_alpha_max -->) the 2008 bound sits
30.4 <!-- claim: h2co2_present_below_prior_at_alpha_max_pct --> % lower than the
1994 one. Table 10 lists 1 <!-- claim: h2co2_points_above_crossing --> film at a
higher selectivity than $\alpha^\star$; Fig. 10 shows
4 <!-- claim: fig10_films_above_crossing --> (eye readings; a circle hidden behind
another would add to them).

**Points above the line.** 19 <!-- claim: points_above_present_bound --> of the
117 <!-- claim: points_total --> points tabulated as close to the present
bound lie above it (16 <!-- claim: points_above_whatever_rounding --> whatever
the rounding of the printed values), by up to a factor
3.49 <!-- claim: excursion_max -->. The line has been redrawn since for some gas pairs (2015 and
2019 papers, cited on the page, not consulted), so a point above it is not
impossible. The excursions mix the position of a line drawn by eye with errors in the data; the page does
not separate the two.

**The prior constants.** The digits of all
18 <!-- claim: prior_values_equal_1991_text --> values of $k$ and $n$ in the
machine-read text of the 1991 paper equal Table 12's prior block. The two pairs
from the 1994 paper, H2/CO2 and He/CO2, are not checked.

## Validation

- **V1**, Tables 13a/13b from Table 12: median deviation
  0.017 % <!-- claim: t13_identity_median_abs_rel -->,
  25 <!-- claim: t13_rows_inside_loose_band --> of 26 <!-- claim: t13_rows --> rows inside a generous
  printing band; 13a O2/N2 misses by -0.612 % <!-- claim: t13a_o2n2_rel -->.
- **V2** is a consistency identity, not a second route: its residual is the
  difference of two V1 residuals.
- **V3**, the second route: a covering line re-estimated from the 117 points
  (which Robeson chose for being close to his line, so agreement on size is partly
  built in).
  At each pair's geometric-mean selectivity it agrees on the size of the shift
  to 0.086 <!-- claim: envelope_offset_max_abs_wide_span --> decades on the
  well-levered pairs (up to
  0.543 <!-- claim: envelope_offset_max_abs_wide_span_max_over_alpha0 -->
  across references) and does not reproduce the front-factor share (median
  0.43 <!-- claim: envelope_implied_share_median -->).
- **V4**, the break table: single defects (sign and log conventions, glyph,
  digit and row errors in Tables 12, 1–11 and 13, two algebra slips), each
  claim recomputed under each; every claim fails at least one row.

## Corrections

- 2026-12-22: stated that the paper "does not state the crossing" of the two
  H2/CO2 bounds, that it is "a consequence the paper does not draw", and that
  without one tabulated point "Result 2 has nothing to stand on". Fig. 10 (p. 396)
  draws both lines and shows them crossing; only the text is silent. The figure
  shows 4 <!-- claim: fig10_films_above_crossing --> films (a lower limit) at
  higher selectivity than the crossing, of which Table 10 lists one.
- 2026-12-22: stated that for a given selectivity there is a "permeability no
  homogeneous polymer film has beaten"; 19 <!-- claim: points_above_present_bound -->
  of the tabulated points lie above the line.
- 2026-12-22: stated that the selectivity gain reproduces "the paper's own ranking
  of which bounds moved most". It finds only the three "significant" pairs, and so
  does the distance between the lines at right angles.
- 2026-12-22: stated that the 1991 paper is "not on disk". Its machine-read text
  was, and it confirms the digits of nine prior pairs.
- 2026-12-22: gave "primarily a slight slope change" and a warning about the
  low-permeability end as the paper's account of the H2/CO2 slope. The paper
  (p. 396) names poly(trimethylsilylpropyne) points at the higher permeability end
  as the cause; the few low-permeability points are only a reservation.
- 2026-10-30: stated that $\alpha = 1$, where $\Delta\log k$ is the shift, lies
  "outside every dataset in the paper" and that "no pair's data reach" it, and
  that the envelope's $\Delta\log k$ is extrapolated "one to four decades
  outside the data". $\alpha = 1$ lies inside the tabulated range of
  5 <!-- claim: pairs_alpha1_inside_range --> of the nine pairs (He/CH4,
  He/CO2, H2/CO2, H2/CH4, He/N2) and below every point of the other four.
- 2026-10-30: stated that the envelope offset is "systematically positive".
  Its sign depends on the reference: at each pair's geometric-mean
  selectivity it is positive for 7 <!-- claim: envelope_offsets_positive -->
  pairs and negative for 4 <!-- claim: envelope_offsets_negative -->. What
  holds at every reference is the slope: the covering line is shallower than
  the printed one for 10 <!-- claim: envelope_dn_positive --> pairs.
- 2026-10-30: printed the V2 identity with the V1 residuals added; with
  $\rho = P_{k\alpha^n}/P_{\text{printed}} - 1$ they are subtracted.
- 2026-10-30: stated that the 117 points come from "roughly 65 primary
  papers"; they cite 44 <!-- claim: references_cited --> distinct references.
- 2026-10-30: stated that for He/H2 "the slope term contributes at most 3.0 %"
  of the shift; 3.0 % <!-- claim: heh2_spread_over_shift --> is how much the
  shift varies across the pair's range, and the slope term itself reaches
  3.1 % <!-- claim: heh2_slope_term_max_frac --> at the largest tabulated selectivity.
- 2026-10-30: the literal printing band of Table 13a's N2/CH4 row was computed
  from the product cell read as a number, which drops the printed trailing zero
  of `0.270`, giving that row's literal band as
  8.43 % <!-- claim: t13a_n2ch4_band_tight_float_read --> instead of
  0.92 % <!-- claim: t13a_n2ch4_band_tight -->; no count changes.
- 2026-10-30: stated that V1 would show a wrong digit in any transcribed
  (k, n) "at orders of magnitude above" its median deviation, and that V1 and
  V2 "genuinely pin the final printed digit of n(He/H2)". A last-digit error
  in n(He/H2) leaves all 4 <!-- claim: v1_heh2_rows_inside_tight_band -->
  He/H2 rows inside their literal printing bands; V1 detects misread glyphs,
  lost digits and dropped commas, and a last-digit error is caught only
  against the committed values.
- 2026-12-27: the Reuse section spoke of nine pairs for "comparing 1991 with 2008". The prior bounds of two of the nine, H2/CO2 and He/CO2, are from the 1994 paper, so seven pairs compare 1991 with 2008.
- 2026-12-27: the Reuse section said of the two data files that both "carry the caveats above in their sidecars". The sidecars do not carry cautions 2 to 4, nor the note on later lines.
- 2026-12-27: the opening gave the share of the front factor "at each pair's mean selectivity" without saying that this is the geometric mean, and that the median share is smaller when the 2008 line is redrawn to cover the tabulated points.
- 2026-12-27: the excursions above the line were called a measure of what "by eye" amounts to. They can also contain errors in the data; the paper itself doubts two of the points (pp. 392 and 395).

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/H1.8-robeson-upper-bound/index.py   # after editing index.py
python scripts/run_kernels.py pages/H1.8-robeson-upper-bound
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/H1.8-robeson-upper-bound/test_model.py
```
