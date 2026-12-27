# B3.1 Shrinking-core model for non-catalytic gas–solid reaction

From Yagi, S. & Kunii, D., *Studies on combustion of carbon particles in flames
and fluidized beds*, 5th Symposium (International) on Combustion, 231–244 (1955).

**A single textbook law of the shrinking core gives the time for complete conversion only if its own
resistance holds nearly all of the total: used with its own coefficient, it predicts a time that is
short by the share of the resistances it leaves out. An error of at most 5 % in that time needs one
resistance with at least 95 % of the total, which holds on
43 % <!-- claim: frac_time_within_5pct --> of a map with logarithmic axes from `0.001` to `1000` in each of the two ratios of coefficients.
If all three coefficients are known, add the times of the three laws: the sum is exact at every
conversion. The curve of conversion against time is more forgiving: once the total time is known, the
nearest of the three laws departs from it by at most 5 % of that total time on
71 % <!-- claim: frac_within_5pct --> of the same map. All this holds for a nonporous sphere of constant size
in gas of constant concentration, isothermal, with a first-order reaction and quasi-steady gas in the
ash layer.**

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb` |
| `index.ipynb` | the executed notebook; runs in about 27 s |
| `model.py` | eq. (6), the integrated resistances, the sum of the three times, the maps of the time and shape errors and the crest, and the pymrm ash shell |
| `test_model.py` | fast checks of `model.py` and one stored claim |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `agreement.json` | the claims, format 2, written by the last cell |

No `data/` directory: this is a tier 6 analytic page and has no experimental
content. That is stated on the page rather than papered over.

## The paper and the textbooks

Textbooks give three limiting conversion–time laws for the shrinking core. This
paper gives the **single equation all three come from**, Eq. 6, and refers for it to
earlier papers of the authors in two Japanese journals (its refs. 3 and 4). Levenspiel's
*Chemical Reaction Engineering* (3rd ed., 1999, Eq. 32a) prints the same result as a
sum of the three times and credits Yagi and Kunii.

The scan's text layer is unusable for equations (it renders `θ_B` as `0B` and
loses ω and γ in Eq. 6), so both equations were read off 600 dpi
renders.

## The check that establishes the reading

Eq. 6 was read from a page image, so it needs verifying. Two independent routes:

1. It is exactly 0 at *r*/*R* = 1 and exactly 1 at *r*/*R* = 0 for **any**
   (ω, γ), which only happens if the numerator collapses to the denominator term
   by term, i.e. only for the printed coefficients.
2. Integrating the moving boundary from the three local resistances in series,
   which the paper does not print and whose mean over the core radius is Eq. 5,
   without ever looking at Eq. 6, gives the same function to round-off, 6.9e-16 <!-- claim: eq6_vs_integrated_worst -->,
   over twelve decades of *k*_c/*k*_f. That
   route independently recovers the factor 3 on the film term and the 12 in
   *k*_d1 = 12𝔻/*D*_p; the break table drops each in turn and the claim fails.

Eq. 6 also collapses to all three classical laws in the right limits: the gap
is proportional to the small parameter, 8.2e-10 <!-- claim: eq6_to_film_limit -->
for γ = 1e-9 (film), 2.3e-8 <!-- claim: eq6_to_ash_limit --> for ω = 1e7 (ash) and
3.8e-10 <!-- claim: eq6_to_reaction_limit --> for ω = 1e-9 (reaction).

## The pymrm shell solve

The quasi-steady gas profile in the ash shell is solved by pymrm (spherical
`construct_div`, Robin condition on each face) and the flow to the core is read as
the discrete gradient on the core face with `compute_boundary_values`. It meets the
closed-form series resistance to 2.1e-6 <!-- claim: shell_solve_worst_rel_err -->
at 400 cells on six cases (thin to thick shell), with observed orders 1.90 <!-- claim: shell_order_finest_min -->
to 1.97 <!-- claim: shell_order_finest_max --> on
the finest triple of a 25 to 400 cell ladder (the thick shell approaches 2 from
below). The solve conserves the flow: the flow to the core equals the flow delivered
by the film to round-off, 3.3e-12 <!-- claim: shell_conservation_gap -->, and the
finest ladder difference is at least 1e3 times that round-off.

## What the page adds

Two maps over (ω, γ), six decades in each group. The first is the error of the
**time**: Eq. 6 is the sum of the three laws, each with the time of its own
resistance, to round-off, 1.5e-12 <!-- claim: sum_of_times_gap -->. So one law used
alone is short by one minus the share of its resistance. It is within 5 % on
43 % <!-- claim: frac_time_within_5pct --> of the square and within 2 % on
28.9 % <!-- claim: frac_time_within_2pct -->.

The second is the error of the **shape**, with the total time of the three
resistances given: some single law is within 5 % of that time on 70.8 % <!-- claim: frac_within_5pct -->
of the square and within 2 % on 51.3 % <!-- claim: frac_within_2pct -->.
A right shape does not give the time: at the
page's example point the nearest law is that of the reaction, 5.0 % <!-- claim: example_shape_error -->
off in shape, while the reaction is 49 % <!-- claim: example_reaction_share -->
of the resistance, so the reaction law alone
gives half the burnout time. All these fractions depend on the decades chosen.

The largest shape error on the grid is 20.5 % <!-- claim: worst_single_law_error -->.
The worst case itself lies on a crest in γ near 0.855 <!-- claim: crest_gamma_omega1e6 --> where the film law and the
reaction law are equally far from Eq. 6, a kink that a grid in γ undersamples. The
crest error rises with ω: 20.49 % <!-- claim: crest_error_omega1e3 --> at the
map edge ω = 1e3 and 20.49 % <!-- claim: crest_error_omega1e6 --> at ω = 1e6, the
limit ω → ∞ being the worst case. There the reaction resistance is under 0.1 % <!-- claim: crest_reaction_share_omega1e3 -->
of the total, so along the crest only
the film and the ash layer matter. Both maps are grid counts, computed on
a ladder of grids.

## The sign trap

Both shell boundary conditions use the **outward** normal. At the core face that
normal points toward the centre, so the reacting condition is
`{"a": D, "b": kc, "d": 0.0}`, structurally the same as the film condition, not
opposite to it. Write it with the inward normal and the reaction resistance counts as
negative. In all six <!-- claim: inward_normal_negative_core_cases --> shell cases the
reaction holds less than half of the resistance: the concentration at the core goes
negative, while the flow to the core stays positive, up to 15.3 <!-- claim: inward_normal_flow_ratio_max -->
times too large. Above half, the flow changes
sign and the core appears to emit gas.

## Not computed, deliberately

No burnout time appears, because the paper gives no ash diffusivity. The reaction
coefficient does follow from the paper: Parker and Hottel's correlation is given for
the specific combustion rate `K_c`, and the units in the Nomenclature, the ideal gas
law and the molar mass of carbon turn it into
`k_c1 = A sqrt(T) exp(-44000/RT)` with *A* = 6.53e7 <!-- claim: kc1_prefactor -->
cm/(s K^0.5), which agrees with the `k_c1` line printed in the paper's Figure 6 within
the reading of the figure, about 6 K. The other curves of that figure are not reproduced. Everything is in ω, γ and θ/θ_B, which is what Eq. 6 needs.

## Corrections

- 2026-11-02: said some single law is within 2 % on 52 % of the six-decade
  plane. The count was taken on a 90 × 90 grid (51.56 %); on 180, 360 and 720
  points per side it is 51.42, 51.35 and 51.30 % <!-- claim: frac_within_2pct -->,
  so the fraction is 51 %. The 5 % fraction (71 %) moves from 71.2 to
  70.8 % <!-- claim: frac_within_5pct --> and stays 71 % to two digits.
- 2026-11-02: said the worst case of the map is at ω = 11, γ = 0.8. That is the
  maximum of the 90 × 90 grid, taken on an undersampled kinked crest. The grid
  argmax moves with the grid (ω = 11, 25, 52 and 128 on 90, 180, 360 and 720
  points per side) and is not the worst case. Maximising over γ directly, the
  crest error rises with ω to 20.49 % <!-- claim: crest_error_omega1e6 --> at
  ω = 1e6, γ = 0.855 <!-- claim: crest_gamma_omega1e6 -->; the supremum is the
  limit ω → ∞. The level stays 20 % to two digits, 20.5 % on the finest grid.
- 2026-12-22: the page asked "which law may you actually use, and how wrong is it?"
  and answered "some single law is within 5 % on 71 % of the plane and within 2 % on 51 %".
  Those fractions are the error of the curve shape with the total time given. The
  time that one law predicts from its own coefficient is within 5 % on 43 % <!-- claim: frac_time_within_5pct -->
  and within 2 % on 28.9 % <!-- claim: frac_time_within_2pct -->
  of the plane.
- 2026-12-22: said "`k_c1` cannot be recovered from the paper". The units in the
  Nomenclature give the conversion: *A* = 6.53e7 <!-- claim: kc1_prefactor --> in
  `k_c1 = A sqrt(T) exp(-44000/RT)`, which agrees with the line printed in the paper's Figure 6.
- 2026-12-22: said of Eq. 6 that "almost nobody quotes it". Levenspiel's *Chemical
  Reaction Engineering* prints it as a sum of three times and credits Yagi and Kunii.
- 2026-12-22: said "Eq. 6 IS the integral of eq. 5's three resistances". The rate
  printed in Eq. 5 is a constant mean rate, whose integral is θ/θ_B = 1 - r/R. Eq. 6
  is the integral of the three local resistances, and Eq. 5 is their mean over the core radius.
- 2026-12-22: said that with the inward normal at the core "the core appears to emit gas".
  That holds only when the reaction has more than half of the resistance. In the six shell
  cases of the page the core concentration goes negative and the flow to the core stays positive.
- 2026-12-22: said that `Shell` "extends directly" to a diffusivity that depends on radius.
  `Shell` takes a constant diffusivity; the Reuse section names the changes it needs.
- 2026-12-22: printed the pressure in Parker and Hottel's correlation as P_o. The paper
  prints P_1, the oxygen pressure.
- 2026-12-27: said "A lump of carbon burning in air develops an ash shell". A particle of pure
  carbon leaves no ash and shrinks. The page is about a particle that keeps an ash layer.
- 2026-12-27: the title and the opening spoke of "the conversion time". The rule of one resistance
  with at least 95 % of the total is for the time for complete conversion; at partial conversion
  the relative error of the time can be much larger. The opening now also names the
  constant gas concentration around the particle.
- 2026-12-27: said of the scan's text layer that it "drops the exponents in Eq. 6's numerator", that it
  changes a velocity range in Table 1 and that Tables 2 and 3 "transcribe cleanly". The exponents are there,
  Table 1 has no velocity range, and in Tables 2 and 3 powers of ten and range signs are lost.
- 2026-12-27: said that `Shell` has "the geometry of every ash-layer, product-layer or
  shell-progressive problem". It is for a sphere; a cylinder or a plate needs other areas in the flow
  functions. A core that also reacts inside needs a second domain, not only a source term.
