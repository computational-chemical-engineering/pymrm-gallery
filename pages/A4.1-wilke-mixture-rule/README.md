# A4.1: Fick's law with Wilke's mixture rule for the effective diffusivity

**Wilke's rule gives each species in a gas mixture one effective diffusivity,
built from the binary ones; at a given composition it is exact when every other
species stands still. On the eight ternary gas films of his own paper, each with
one stagnant and two diffusing gases, the rule at the mean film composition
misses the exact Stefan-Maxwell flux by
24.2 % <!-- claim: wilke_rule_min_err_minority_flux --> to
86.6 % <!-- claim: wilke_rule_max_err_minority_flux --> for the smaller of the
two fluxes, and stays within
2.31 % <!-- claim: wilke_rule_max_err_dominant_phi_near_1 --> only for a species
that carries nearly the whole net flux, in films where the other moving gas is
dilute (largest mole fraction
0.0333 <!-- claim: dominant_phi_near_1_other_gas_max_y -->). The cause is the flux of the other
species, which the rule weighs with its mean diffusivity instead of the binary
one: evaluated at the local composition everywhere in the film, the rule is
still up to 79.2 % <!-- claim: rule_local_composition_max_err --> wrong. Keeping
the flux ratios at the same mean composition, as Wilke's second method does,
brings the worst error down to
12.1 % <!-- claim: method2_max_err_vs_exact -->.**

The weighted-harmonic mixture rule

```
D'_A = (1 - y_A) / ( y_B/D_AB + y_C/D_AC + y_D/D_AD + ... )
```

printed in the abstract of Wilke (1950), reprinted forty-three years later as
eq. (6.1.14) of Taylor and Krishna with `(Wilke, 1950)` inline. Many reactor
models that carry one diffusion coefficient per species in a multicomponent gas
use some version of it.

**The rule is exact when the other species are genuinely stagnant.** That is not
an approximation but an algebraic identity, so a page that reports agreement
there reports arithmetic. This page therefore goes where it is not exact, and
the paper itself supplies the place: eight ternary test examples, each solved
three ways, with the exact Stefan-Maxwell solution printed beside the rule as
Table 1.

## Headline

Against the exact solution of Wilke's own eight problems, computed here:

| | max error | median error |
|---|---|---|
| **Method 1**, the rule at the arithmetic-mean composition | 86.6 % <!-- claim: wilke_rule_max_err_vs_exact --> | 21.6 % <!-- claim: wilke_rule_median_err_vs_exact --> |
| **Method 2**, the rule with the flux ratios restored, at the same mean composition | 12.1 % <!-- claim: method2_max_err_vs_exact --> | 0.18 % <!-- claim: method2_median_err_vs_exact --> |
| the rule at the *local* composition, nothing frozen | 79.2 % <!-- claim: rule_local_composition_max_err --> | 19.6 % <!-- claim: rule_local_composition_median_err --> |
| **null**, weighted *arithmetic* mean instead of harmonic | 212.7 % <!-- claim: arithmetic_null_max_err_vs_exact --> | 22.2 % <!-- claim: arithmetic_null_median_err_vs_exact --> |

Three readings of that table matter more than the numbers themselves.

- **The split is by flux share.** On the species whose flux is at least half the
  larger of the two the rule is 7.7 % <!-- claim: wilke_rule_median_err_majority_flux -->
  off at the median, but up to 30.5 % <!-- claim: wilke_rule_max_err_majority_flux -->
  where the two fluxes are comparable (Examples I to III); in these films it is
  small only when one species carries nearly the whole net flux, and there the
  other moving gas is dilute. In the examples whose dominant
  species has `|φ - 1|` below
  `0.05` (IV to VIII) it is never worse than 2.31 % <!-- claim: wilke_rule_max_err_dominant_phi_near_1 -->
  on that species. On the minority species it is 24.2 % <!-- claim: wilke_rule_min_err_minority_flux -->
  to 86.6 % <!-- claim: wilke_rule_max_err_minority_flux --> off, and the sign is
  not even consistent: +86.6 % <!-- claim: wilke_rule_err_IV_B --> on Example IV,
  -41.3 % <!-- claim: wilke_rule_err_VII_B --> on Example VII.
- **The cause is the flux of the other species.** At any one composition the rule
  differs from the Stefan-Maxwell equations only in the coefficient of that flux:
  the mean `D'_i` in place of the binary `D_ij`. Evaluated at the local composition
  everywhere in the film, so that nothing is frozen, it is still 79.2 % <!-- claim: rule_local_composition_max_err -->
  wrong at worst, and for 4 <!-- claim: minority_fluxes_out_of_reach --> of the five
  minority fluxes no composition in the film gives the diffusivity that is needed.
  Wilke tested the mean composition as "the first possible explanation" on
  Example IV and rejected it (journal pp. 98 and 99): the method "does not
  completely account for the effects of simultaneous diffusion of various
  components". Written out, the coefficient of his Method 2 is the exact
  Stefan-Maxwell effective diffusivity, eq. (6.1.7) of Taylor and Krishna (after
  Bird et al., 1960), at the same arithmetic-mean composition; only the clip for
  negative factors differs. Its remaining error, 12.1 % <!-- claim: method2_max_err_vs_exact -->
  at worst, is what freezing the composition costs.
- **The arithmetic mean is worse.** The weighted arithmetic mean that J. H. Arnold
  attributes to Hougen and Watson *in the paper's own printed Discussion* errs more
  than the rule on 12 <!-- claim: arithmetic_null_worse_fluxes --> of the 16 fluxes,
  and its worst error is 212.7 % <!-- claim: arithmetic_null_max_err_vs_exact -->.
  The medians, 21.6 % <!-- claim: wilke_rule_median_err_vs_exact --> and
  22.2 % <!-- claim: arithmetic_null_median_err_vs_exact -->, happen to be close.
- **Wilke's own exact column is not uniformly good either.** Reproducing his
  Method-3 column against the page's exact solution, every cell but one is within
  2.31 % <!-- claim: table1_method3_repro_second_max -->, and Example VI's `N_A`
  is 10.42 % <!-- claim: table1_method3_repro_max_reldev --> out. That cell is
  the minority-flux species again, and it is his hand solution of the
  transcendental pair, not a reading error. It is reported at full weight; the
  page excludes nothing from the Method-2 or Method-3 reproduction.

## What pymrm adds

Not the answer: the exact problem is a 2 x 2 linear system with constant
coefficients and a closed-form solution, derived on the page. The finite-volume
film (`construct_grad`, `construct_div`, face compositions from
`compute_boundary_values`, `NumJac` and `pymrm.newton`) knows only
`N = -c [B]^-1 grad(y)` and `div N = 0`; on a nested ladder it converges onto the
closed form at observed orders of at least 1.99 <!-- claim: pymrm_grid_order_min -->
and at most 2.02 <!-- claim: pymrm_grid_order_max -->, with a worst flux error of
5.5e-6 <!-- claim: pymrm_vs_closed_form_reldiff_n320 --> at 320 cells. That is
the independent check on the closed-form derivation, and the formulation that
survives when the constant coefficients do not (a reacting film,
composition-dependent diffusivities). `pymrm.checks.find_roots`
finds every flux pair as a scanned root and reports how many there are: one per
problem, all 32 <!-- claim: examples_with_one_root_each_method --> of them.

## Source, and which Wilke it is

C. R. Wilke, *"Diffusional Properties of Multicomponent Gases"*, **Chemical
Engineering Progress 46**(2) 95–104, February 1950. No DOI; pre-DOI journal. The
file on disk is a microfilm scan whose text layer is among the two worst in this
library (182 characters extract from journal page 97 and the by-line comes back
as `C.R. WI E`), so **no character on this page comes from the text layer**.
`pdfimages -list` reports JPEG grayscale at 400 × 400 ppi native; everything was
rendered at that resolution, cropped and re-read at digit scale. Table 1 is
printed rotated 90° and was rotated losslessly before reading.

Identity confirmed from the document itself (title page, by-line, affiliation,
running feet `Vol. 46, No. 2` / `CHEMICAL ENGINEERING PROGRESS` /
`February, 1950`, pages 95–104, the Literature Cited that runs to no. 33 and the
signed Discussion) and independently by Taylor and Krishna's reference list.

**This is not the other Wilkes.** It is not the Buddenberg–Wilke *viscosity*
mixture rule (*Ind. Eng. Chem.* **41**, 1345, 1949; *J. Chem. Phys.* **18**, 517,
1950) that Bird/Stewart/Lightfoot and Chapman & Cowling carry when they cite
"Wilke"; that rule appears in *this* paper too, as eqs. (39)–(43) and Table 2,
and is scoped out as a different catalogue case. It is not Wilke & Lee's
binary-diffusivity **estimation** correlation (*Ind. Eng. Chem.* **47**, 1253,
1955), a different paper, journal, year and equation. It is not Wilke–Chang.

**Second witness.** Taylor & Krishna (1993), *Multicomponent Mass Transfer*,
Wiley, read at its native 600 ppi: section 6.1.2 (p. 125) prints the general
effective diffusivity, eq. (6.1.7), whose second sum lacks its factor `x_i` (the
balance requires it, and their eq. (6.1.11) has it); section 6.1.3 (printed p. 126) prints the
rule as eq. (6.1.14) with the attribution inline and states its condition;
section `8.6` (p. 204) records the pedigree; Example 8.5.1 (pp. 201–203),
"based on experiments conducted by Fairbanks and Wilke (1950) with a view to
assessing the validity of Wilke's effective diffusivity formula", is reproduced
in full. Note for `docs/papers-inventory.yaml`: the pedigree sentence is in
section `8.6`, not `8.7`, and the exact/linearised comparison is sub-section
`8.6.1` (p. 208) together with 8.5.5 (p. 203).

## Files

- `index.py` / `index.ipynb`: the page (paired by jupytext; edit `index.py`).
- `model.py`: the film equations, the three exact routes, Methods 1 and 2, the rule
  at the local composition and the effective diffusivity with the flux ratios kept.
- `test_model.py`: fast checks of `model.py`, against the committed claims.
- `data/wilke-1950-table1.csv`: every cell of Table 1 (tier 6).
- `data/wilke-1950-printed-intermediates.csv`: the sample calculation, the
  Example-VI film-pressure-factor paragraph, the Example-IV diffusivity
  averages, and the paper's own accuracy claim (tier 6).
- `data/taylor-krishna-1993-example-8-5-1.csv`: the second witness's worked
  example (tier 6).

**No other page's dataset is loaded**, so the cross-page reconciliation rule does
not apply. No figure is digitised and no page image exists anywhere in this
directory.

## Two printed defects, proved from the paper's own numbers

1. **Two missing minus signs.** Table 1's Method-1 `N_B` for Examples I and II
   is printed without a minus, while the structurally identical Example III
   prints one. The magnitudes agree with Method 1 to within 0.06 % <!-- claim: method1_sign_defect_magnitude_dev -->
   , so the signs are lost, not
   the numbers.
2. **Eq. (22)'s first bracket.** Printed as `[1/D_AB - 1/D_AC]`; every other
   subscript in (22) is (21)'s under A and B exchanged with `D_AC -> D_BC`.
   Shown symbolically: (21) reproduces the Maxwell-Stefan balance identically,
   (22) does so only with `D_BC`, and (21)+(22) integrates to the paper's own
   eq. (23) only with `D_BC`. Eq. (23) is not in doubt: 8 <!-- claim: eq23_pairs_inside_1pct -->
   of the ten printed Method-3 pairs satisfy it inside `1 %`.

Both are **reported, never repaired**: the CSV stores every cell as
printed, except the one digit of the next paragraph. So are two printed *typos*, quoted with `[sic]` rather than silently
corrected: journal p. 100 prints *"a maximum **derivation** of less than 10%"*
(crisp at native resolution, not a degraded "deviation"), and Taylor & Krishna's
printed p. 126 reads *"When species i diffuses through **a** n − 1 stagnant
gases"*.

**One digit of Table 1 is unclear on the scan and is read from the paper's own
numbers.** The second decimal of the Method-1 `N_A` of Example VI is a filled blob,
unlike the open zeros of the same row, and the scan does not decide between a
0 and a 9. The CSV stores -0.194. The paper's text on journal p. 99 states the
film pressure factor of that cell: *"In Example VI the film pressure factor for the
diffusion of A as calculated under Method 1 is 288 mm."* The stored pair gives
284.3 <!-- claim: pf_A_from_printed_cell --> mm for A, Method 1 solved here gives
287.4 <!-- claim: pf_A_exampleVI_method1 --> mm, 1.2 <!-- claim: pf_A_exampleVI_half_units -->
half-units of the printed last digit away, and the same paragraph's other three
numbers round to their printed values. The reading -0.104 gives a much larger
value. The same passage says of its argument: *"This would account for the high value for
the rate of diffusion of A obtained by Method 1 compared with the correct result
obtained by Method 3."* Method 3 prints -0.105, so the Method-1 value must be larger
in size: -0.194 is, -0.104 is not.

One reference number in the paper is also wrong and is flagged rather than
silently mapped: Wilke cites "(25)" for both *"Sherwood (25) presents
differential equations"* and *"Gilliland (25) has integrated (21) and (22)"*,
but his ref. 25 is *Sherwood, T. K., Ibid., p. 11 (1937)*, the same book as
ref. 24, while Gilliland & Sherwood (1934) is his ref. **12**.

Two further cells are left unrepaired because the paper does not settle
them. Example I's third Method-3 set, `(4.14, −3.93)`, misses eq. (23) by
-13.2 % <!-- claim: eq23_exI_set3_resid --> against a 0.73 % <!-- claim: eq23_exI_set3_round_bound -->
rounding bound; holding `N_A` the equation wants `N_B` = -3.723 <!-- claim: eq23_exI_set3_NB_required -->
and holding `N_B` it wants `N_A` = 4.302 <!-- claim: eq23_exI_set3_NA_required -->. Over all changes of one digit, the best for `N_B` gives `N_B` = -3.73 <!-- claim: eq23_exI_set3_best_NB_digit_value -->
with a miss of 0.44 % <!-- claim: eq23_exI_set3_best_NB_digit_resid -->, inside the
rounding bound, and the best for `N_A` leaves 3.1 % <!-- claim: eq23_exI_set3_best_NA_digit_resid -->.
The paper does not settle which value was meant.
Example III's pair misses by +9.4 % <!-- claim: eq23_exIII_resid -->
against a 0.38 % <!-- claim: eq23_exIII_round_bound --> bound. The last digit of its
`N_A` is ambiguous on the scan: read as 8 here, it may be a 3, and then the miss is
+7.3 % <!-- claim: eq23_exIII_resid_alt_reading -->. Over both readings the best
change of one digit still leaves 0.54 % <!-- claim: eq23_exIII_best_one_digit_resid -->,
outside the rounding but inside the 1 % that the other pairs meet, so a single misprint
is possible but not shown.

## The paper's own accuracy claim for Method 2

*"a maximum derivation [sic] of less than 10%"* holds on Wilke's own two printed
columns, 9.07 % <!-- claim: method2_max_dev_on_printed_columns -->, and still
holds when Example VII's alternative Method-3 reading is taken, 9.95 % <!-- claim: method2_max_dev_on_printed_alt_reading -->
. Against the exact
solution it fails: 12.1 % <!-- claim: method2_max_err_vs_exact -->.

## Two ambiguous glyphs, settled by arithmetic

Table 1's header multiplier and the exponent in the p. 101 line
`N_A = −0.105 × 10^?` are both **illegible at native resolution**, and the pixel
shape is not used. Both are fixed to `1e5` by arithmetic: Method 1 for Example I
recomputes onto the printed entry only with that multiplier, and the p. 101
sample calculation's own chain closes on the printed `−0.105` only with it.

## Reproduction of what the paper prints

The p. 101 sample calculation: all 9 <!-- claim: sample_calc_within_print --> printed
steps round to their printed values (largest relative deviation 0.29 % <!-- claim: sample_calc_max_reldev -->
). Table 1 against the printed cells:
Method 1 to 1.92 % <!-- claim: table1_method1_repro_max_reldev --> over the
cells that are not one of the two printed minus signs, Method 2 to 5.80 % <!-- claim: table1_method2_repro_max_reldev -->
and Method 3 to 10.42 % <!-- claim: table1_method3_repro_max_reldev -->
over all sixteen cells. Few cells round to the printed entry: 5 <!-- claim: table1_m1_cells_within_print --> of the Method-1 cells that are not a lost minus sign, 1 <!-- claim: table1_m2_cells_within_print --> of sixteen for Method 2 and 4 <!-- claim: table1_m3_cells_within_print --> of sixteen for Method 3, at the page's chosen R, for which the paper prints units but no value. The Example-IV diffusivity averages: eq. (25) gives 2.2222 <!-- claim: eq25_DppB_exampleIV -->
against a printed `2.22`, and the path integral
2.1571 <!-- claim: path_average_DppB_exampleIV --> against a printed `2.15` from a
graphical evaluation, 1.42 <!-- claim: path_average_DppB_exampleIV_half_units -->
half-units of the printed digit away. Taylor and Krishna's five intermediates
all round to their printed values, largest deviation 9.8e-5 <!-- claim: taylor_krishna_851_max_reldev -->
; their flux formula and Wilke's
eq. (14) at φ = 1 are the same expression, so that agreement is an identity.
The live number beside it: the rule frozen at one composition is off by -0.080 % <!-- claim: tk_frozen_composition_err -->
at the printed interface and by 31.0 % <!-- claim: stagnant_frozen_composition_worst_err -->
at the widest driving force,
with every other species stagnant.

## What the page cannot conclude

**Nothing measured.** Every dataset is tier 6: the authors' own computed
numbers. The paper compares with measurements twice: Figure 1, for toluene in
hydrogen-argon mixtures (from Fairbanks's 1948 M.S. thesis), and Table 2, for
gas-mixture viscosities, which Wilke takes as an indirect indication that eq. (6)
is correct (p. 101). Both are out of scope here and not digitised. The
paper's own Comment section says validity of the Stefan-Maxwell equations *"has
not been established experimentally in multicomponent systems for other than the
stagnant gas case cited here"*, so the exact solution is used here as the
**reference**, and if those equations are wrong for these mixtures then so is
every error bar on the page. This is a model-versus-model reproduction, not a
validation.

**Nothing about these gases.** Table 1's own footnote: the diffusion
coefficients "are estimated and do not correspond to true values".

**Nothing beyond three components.** Every example is ternary with exactly one
stagnant species. Wilke's own extrapolation of Method 2 to more components is
quoted and is not tested.

## Related pages

`A4.2` compares scalar effective diffusivities with Maxwell-Stefan from Krishna
& Wesselingh (1997) on the Duncan-Toor two-bulb measurements; it shares no
dataset, no solver and no number with this page. `A4.9` compares
Maxwell-Stefan with a Fick law using Wilke's diffusivities on the original
measurements. `A4.3`, `A4.4` and `H1.9` are the rest of
the multicomponent-diffusion cluster.

## Corrections

- 2026-11-10: said of the three routes to the exact answer that "the third
  shares nothing at all with either." The pymrm finite-volume film builds its
  face mobility from the same matrix `[B]` that defines the analytic routes'
  system; it shares that matrix and nothing downstream of it (integration
  against discretisation).
- 2026-11-10: printed "Every solve on this page is a bracketed" "root find on a fixed deterministic grid". The pymrm finite-volume film is a Newton solve from a linear start; the flux pairs of the exact problem, of Methods 1 and 2 and of Taylor and Krishna's example are scanned roots.
- 2026-12-23: named the wrong cause of the rule's error: "Keeping the harmonic mean and moving the **composition** takes the worst case to". The frozen composition is not the main cause: at the local composition everywhere the rule is still 79.2 % <!-- claim: rule_local_composition_max_err --> wrong at worst. The rule weighs the flux of the other species with the wrong diffusivity; Method 2 restores the flux ratios at the unchanged mean composition.
- 2026-12-23: the Reuse section gave for a fourth species "the general $B_{ii} = y_i/D_{in} + \sum_{k\neq i} y_k/D_{ik}$". That matrix gives the flux J relative to the mixture. The film needs the one for N: B_ii is the sum of y_k/D_ik over all other species, and B_ij = -y_i/D_ij.
- 2026-12-23: misread cells of Table 1. Example I's preferred Method-3 set was stored as 4.862 and -4.652, the double dagger of the footnote being read as a digit; it is printed 4.86 and -4.65. The Method-1 `N_A` of Examples VII and VIII is 10.73 and 15.73, not 10.72 and 15.72. The claims that move: Method-1 cells that round to the print, now 5 <!-- claim: table1_m1_cells_within_print --> of 13 (was 3); Method-3 pairs inside their rounding bound of eq. (23), now 5 <!-- claim: eq23_pairs_inside_round_bound --> of 10 (was 4); and the worst eq. (23) miss of the consistent pairs, now 0.45 % <!-- claim: eq23_max_resid_consistent_rows --> (was "0.41 %").
- 2026-12-23: said that "$R$ and $T$ are chosen: the paper prints neither." The footnote of Table 1 prints the temperature, 40 °C; only R has no printed value.
- 2026-12-23: the Reuse section said "A spherical pellet is `nu=2` and needs nothing else changed in the residual". It also needs a zero-gradient condition at the centre, the reaction term, and the flux read at the outer face.
- 2026-12-23: the Reuse section said, for a reaction at a face, to "change that face's `bc` dict rather than the residual". The dict sets the gradient, not the flux, so for a rate law its value must be solved for together with the film.
- 2026-12-23: said of the arithmetic mean that "The harmonic-versus-arithmetic choice barely moves the median error". The medians are close by coincidence: the arithmetic mean is worse on 12 <!-- claim: arithmetic_null_worse_fluxes --> of the 16 fluxes.
- 2026-12-23: gave only the median error for the species whose flux is at least half the larger one. The error is up to 30.5 % <!-- claim: wilke_rule_max_err_majority_flux --> where the two fluxes are comparable.
- 2026-12-23: said that "A scalar effective diffusivity applied to all species at once also violates the flux closure it is embedded in" and that `A4.2` shows the same failure. That limit is a separate one, and the errors found here belong to Wilke's diffusivities, not to the scalar form.
- 2026-12-23: said that "Every reactor model that carries one diffusion coefficient per species in a multicomponent gas is using some version of" the rule. Many do; the dilute limit is another common choice.
- 2026-12-23: said that the analytic route disappears with "a fourth species with its own flux". With constant diffusivities a matrix exponential still solves that film; a reaction in the film or composition-dependent diffusivities end it.
- 2026-12-23: gave the Literature Cited of the paper as 30 items; it runs to no. 33.
- 2026-12-26: said that Wilke's rule is safe when "Species $i$ carries essentially all of the net flux ($\phi_i \to 1$, or every other species stagnant), the driving force is small, and you want the flux of *that* species." That is not enough. In the film of the Reuse section, where A carries nearly the whole net flux under a small driving force, Method 1 gives `N_A` off by -19.6 % <!-- claim: reuse_film_NA_err --> and `N_B` -7.26 <!-- claim: reuse_film_NB_method1_over_exact --> times the exact value. The Reuse section names the limiting cases in which the rule holds.
- 2026-12-26: said that the rule stays within 2.31 % <!-- claim: wilke_rule_max_err_dominant_phi_near_1 --> "only for a species that carries nearly the whole net flux". In the five films behind that number the other moving gas is also dilute, with a largest mole fraction of 0.0333 <!-- claim: dominant_phi_near_1_other_gas_max_y -->, so flux share and dilution change together, and the flux share alone does not give a small error.
- 2026-12-26: said "Another film composition in Wilke's rule does not help for most of the minority fluxes". At the better of the two film ends the rule is 9.6 % <!-- claim: rule_better_end_min_err --> to 21.2 % <!-- claim: rule_better_end_max_err --> off on every minority flux, against 24.2 % <!-- claim: wilke_rule_min_err_minority_flux --> to 86.6 % <!-- claim: wilke_rule_max_err_minority_flux --> at the mean composition; at the other end it reaches 228.1 % <!-- claim: rule_worse_end_max_err -->.
- 2026-12-26: said "The paper's only experimental content is Figure 1". The paper compares with measurements twice: Figure 1, for toluene in hydrogen-argon mixtures, and Table 2, for gas-mixture viscosities, which Wilke takes as an indirect indication that eq. (6) is correct (p. 101).
- 2026-12-26: said of Example VI that "The printed cell implies a film pressure factor of 379.9" mm and that "the table cell is the outlier", and counted three printed defects. The second decimal of the Method-1 `N_A` is unclear on the scan. Read as -0.194 the cell implies 284.3 <!-- claim: pf_A_from_printed_cell --> mm and agrees with Method 1 and with the paper's text of p. 99; read as -0.104 it does not. Two printed defects are proved.
- 2026-12-26: said that `film_roots` "returns **every** root on the scanned range". It returns each sign change on a grid of `n_scan` points. A root close to the edge of the range where the logarithm exists can be missed, and the list is then empty.
- 2026-12-26: said of the cheap fix that "when both moving gases are present at both ends the iteration often stops without a root". It can stop without a root, and where it converges the error can exceed the 12.1 % <!-- claim: method2_max_err_vs_exact --> of the eight examples; the Reuse section shows one film of each kind.
- 2026-12-26: said that the exact problem is solved "three independent ways". The three routes share the Stefan-Maxwell balance and differ in the solution method.
- 2026-12-26: said that "Eq. (23) proves one of the two is wrong and does not say which" for Example I's third Method-3 set. Eq. (23) shows that the pair is not a solution. Of all changes of one digit, only one in `N_B` (to -3.73 <!-- claim: eq23_exI_set3_best_NB_digit_value -->) brings it inside its rounding bound; the paper does not settle that.
- 2026-12-27: the Reuse section said, for a reaction at a face, to start the secant iteration "from the film without reaction". That start fails for slow rates. The section now gives a route from fast to slow rates and a simpler one with `exact_solve`.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: the three datasets are committed CSVs in `data/`.
