# J5.3: The gel effect without a switch

Chiu, Carratt and Soong (1983) describe the gel effect, the acceleration of a
radical polymerisation once diffusion slows termination, with one equation for the
termination constant: a reaction and a diffusion resistance in series, so that no
critical conversion has to be chosen. **Run with the printed tables for methyl
methacrylate at the higher of the two initiator loadings, the model gives onsets of the gel effect at conversions of 0.26 <!-- claim: onset_x_50C -->,
0.35 <!-- claim: onset_x_70C --> and 0.44 <!-- claim: onset_x_90C --> at 50, 70 and 90 °C, within 0.01 <!-- claim: onset_max_abs_dev --> of the approximate
values (*"around"*) that the paper reads on its own curves; at the lower loading the same construction misses them
by up to 0.03 <!-- claim: onset_dev_other_loading_max -->.** The authors call the construction *"a qualitative impression"* of
the onset, and seven ways to draw its line spread the answer by up to 0.09 <!-- claim: onset_definition_band_max -->. This
checks the code for `k_t` against conversion, and would show a factor of two in most of
the printed constants, but not in `theta_p`, to which the onsets hardly respond. It does
not check the times, nor the model against measurements, which the paper gives only in
figures.

```
1/k_t = 1/k_t^0 + theta_t * P / exp[2.3 phi_m/(A + B phi_m)]        (eq. 31)
```

The paper criticises the alternatives on book p. 351 for switching diffusion control
on at a *"prescribed critical value"*, *"in a somewhat ad hoc fashion"*. Its
experimental comparison lives in Figures 3 to 9, whose markers are Marten and
Hamielec's data; nothing here is digitised. The authors report discrepancies in the
molecular weights *"around the region of rapid polymerization"* (p. 353).

## What it finds

**The paper's own onset construction, computed instead of read.** Book p. 354
extrapolates *"the sloped region"* of the `log k_t` curve to *"the initial value"*
and says that the intersection *"gives a qualitative impression of the 'onset' of
gel effect"*; p. 353 calls onset *"only a convenient phrase"*. The paper then states
one conversion at each of 50, 70 and 90 °C, introduced by *"around"*. Reconstructed as a least-squares line over the decades `L_0-2` to `L_0-4`, the
model gives 0.25516 <!-- claim: onset_x_50C -->, 0.34838 <!-- claim: onset_x_70C --> and 0.44034 <!-- claim: onset_x_90C -->, off
the printed values by -0.00484 <!-- claim: onset_dev_50C -->, -0.00162 <!-- claim: onset_dev_70C --> and -0.00966 <!-- claim: onset_dev_90C -->,
with the increase with temperature reproduced.

**Those are at the higher initiator loading of Table II.** Figures 10 to 12 plot both
loadings and the sentence names neither; on the other one the construction misses by
up to 0.03126 <!-- claim: onset_dev_other_loading_max -->.

**The limit on that number is the sentence, not the arithmetic**: the
defensible readings of *"the sloped region"* and *"the initial value"* that the
notebook lists spread the answer by 0.09009 <!-- claim: onset_definition_band_max -->, while the resampling grid moves it by
1.311e-05 <!-- claim: onset_resample_floor_max_rel --> relative (so five
decimals are quoted, not six) and a second integration, in conversion instead of time and from the same state at `x = 0.02`,
reproduces it to below 1e-10 <!-- claim: onset_two_route_max_rel -->
relative. That number is the error of the integrations. It does not contain the error of the resampling grid, because both routes are read on the same grid,
nor an error in the start state or the rate functions, which both share. The notebook prints the one reading the band
does not cover, the steepest-slope tangent. It is left out because its tangent point
lies in the glass-effect region, where `k_p` has fallen to 0.0485 <!-- claim: steepest_kp_ratio_max --> of its initial
value or less, and not on the slope behind the bend. With it the spread would be
0.22 <!-- claim: onset_band_with_steepest_max -->.

**The paper's own correlations, recomputed from its own Table II.** Least-squares
lines through Table II's values give 34.908161 <!-- claim: dE_theta_t_0258_kcal --> and
34.516600 <!-- claim: dE_theta_t_01548_kcal --> kcal/mol for `theta_t`, the first
2.67 % <!-- claim: dE_theta_t_rel_vs_printed --> from the printed value, and
27.771564 <!-- claim: dE_theta_p_kcal --> for `theta_p`, 0.82 % <!-- claim: dE_theta_p_rel_vs_printed --> from the printed value. Figure 15's
*"All three points fall on the same straight line"* holds to 8.819e-04 <!-- claim: A_linear_in_Tgp2_max_rel --> relative, against 1.535e-02 <!-- claim: A_null_linear_in_T_max_rel --> for the same three points fitted
linearly in `T`, 17.4057 <!-- claim: A_null_gain --> times worse, with
neither form nested inside the other. The `T_gp` that would make the three `A`
values exactly collinear is 111.42857 <!-- claim: Tgp_implied_C --> °C,
inside the interval the printed rounding of `A` admits, so the three cells
cannot tell it from Table I's value.

**What that ratio is evidence *for* is concavity in `T`, not the quadratic form**: the
gain falls to 3.5347 <!-- claim: A_gain_min_at_Tgp_band_ends --> at an end of that `T_gp` interval, other two-parameter regressors
beat linear-in-`T` as well, and what all of them read is the second difference of `A`,
-0.007000 <!-- claim: A_second_difference -->.

**"Only a small number of adjustable parameters", counted and then exercised.**
The paper sets itself that aim (p. 349) and names 4 <!-- claim: n_named_params --> parameters (p. 352). Table II holds
13 <!-- claim: n_fitted_distinct --> distinct values, one of them `B`, fixed at `0.03`. The paper's own Figures 13 and 15 compress them, reproducing `A` to
0.0882 % <!-- claim: compress_A_max_rel --> and `theta_p` to 8.3695 % <!-- claim: compress_theta_p_max_rel --> but `theta_t` only to 18.8281 % <!-- claim: compress_theta_t_max_rel -->, which moves the onset conversion by
0.01633 <!-- claim: onset_compressed_shift_max -->. The compression is true
as a procedure and lossy as an identity.

**"In a somewhat ad hoc fashion".** Eq. 31 and 32 carry no branch, but the model
still has a parameter that sets where the gel effect appears: halving and doubling
the fitted `theta_t` at 50 °C moves the reconstructed onset by -0.21735 <!-- claim: onset_per_decade_theta_t --> per
decade. What the model removes is the switch, not the fitted parameter. A factor 10 in `theta_p`, up or down, moves an onset at the higher loading by 0.008877 <!-- claim: onset_theta_p_x10_max --> in the largest case, so the onsets say little about `theta_p`.

**The curvature argument of p. 353 holds at 50 °C; at 90 °C it holds only for a switch
later than about `x = 0.31`.** At
50 °C the same model with a switch at `x = 0.3` has a conversion curve that is concave
down up to the switch (largest second derivative -1.391e-06 <!-- claim: switch_d2x_max_pre -->), while the published
model turns concave up at `x =` 0.0841 <!-- claim: concave_up_50C -->. At 90 °C the published curve is concave
down up to `x =` 0.30643 <!-- claim: concave_up_lower_x_max --> too, so the sign of the curvature does
not show a switch before that conversion. It does show a switch at the onset, `x = 0.44`: that
curve is concave down up to the switch (largest second derivative -8.5e-04 <!-- claim: switch_d2x_max_pre_90C -->), where the
published one is already concave up. Every onset lies in the concave-up part, the smallest
margin 0.129 <!-- claim: concave_onset_margin_min -->. Before that part the published curve is concave down mainly because
monomer is consumed, the cause the paper names on p. 353 for a curve with a switch; initiator decay adds a
smaller part. At 90 °C the concave-up part starts at 0.2607 <!-- claim: concave_up_90C_initiator_held --> with the initiator held
constant and at 0.0375 <!-- claim: concave_up_90C_monomer_held --> with the factor `(1-x)` of eq. 11 set to 1.

**The quasi-steady-state assumption, at every condition instead of one.** The
paper's *"more than a factor of 2"* is 3.5176 <!-- claim: qssa_lam0_ratio_50C -->
at the condition it plots, with the conversion history still agreeing to
0.038611 <!-- claim: qssa_conv_max_dev_50C --> in `x`; the notebook prints
the factor at the other conditions, where it does not always exceed 2.

**Five identities proved rather than asserted.** Eq. 24 and eq. 26 re-derived
symbolically from eq. 21 (exactly zero); eq. 22's *"Since r_D >> r_m"* shown to
cost **exactly r_m/r_D**, symbolically and then a second time through the flux a
pymrm spherical-shell BVP actually computes, within 1.858e-05 <!-- claim: eq22_rm_over_rD_max_dev --> over five ratios on the finest shell;
with a constant `r_m/r_D` this leaves the fitted model as it is, because the exact result
only replaces `theta_t` by `(1 - r_m/r_D) theta_t`. The moment equations 12 to 17 are reproduced from eq. 4a, 4b
and 5, with eq. 5 extended to `n = 1` (the paper prints `n >= 2` and assumes long
chains), summed over a seeded population to a relative residual below 1e-14 <!-- claim: moment_identity_ktc_max_rel -->, including the `k_tc` terms, which
Table I sets to zero and which therefore **no condition the paper reports ever
exercises**.

**The limiting conversion is an ordering, not a limit.** The paper's *"limiting
conversion at long times"* is reproduced as an **ordering** (0.95535 <!-- claim: xlim_50C --> at 50 °C, rising with temperature, the smallest step 0.011165 <!-- claim: xlim_monotone_margin --> at a stated rate threshold, which the model reaches at 50 °C only after 1068 <!-- claim: xlim_50C_time_min --> min, long after Figure 3 ends), but this model
has **no limiting conversion in the mathematical sense**: as `x -> 1` the
Fujita-Doolittle factor returns to 1, `1/k_p -> 1/k_p^0 + theta_p lambda_0`
stays finite, and `dx/dt` vanishes only through `(1-x)`. Integrated far enough
every condition creeps on towards full conversion and is still rising.

## Printed features, reported and not repaired

- **Figure 3's legend prints `0.01584`** where Table II and the legends of
  Figures 4, 5 and 8 and the captions of Figures 6 and 8 print `0.01548`, the
  last two digits transposed; the legends of Figures 6 and 10 to 13 print `0.01548` too.
  The CSV carries `0.01548`.
- **Table I gives the first-order `k_d` the units `L/min`**, where eq. 1 makes
  them `1/min`. The CSV carries the printed string.
- **Eq. 5 is printed for `n >= 2`**; eq. 15 to 17 follow from it exactly only with `n = 1` included.
- **Book p. 353 reads *"The presence model"*** [sic].
- Eq. 31 and 32 print the base-ten conversion as **`2.3`**, not ln(10). The model
  is run with the printed `2.3` and the alternative is priced: 0.00116 <!-- claim: ln10_onset_shift --> in onset conversion.

## The file straddles three articles

PDF page 1 opens with the end of the **preceding** article and PDF page 10 with the
**next** one (Leonard O. Moore), which has a **Table I of its own**. Every numeral used
here was read on a page whose running head names *this* article.

## Files

- `index.py`, paired with `index.ipynb`: the page
- `model.py`: the model (eq. 10-17 with 29-32, the backward-Euler marcher, the
  shell BVP, the moment identity and the onset construction); `test_model.py`
  checks it
- `data/chiu1983-table1-rate-constants.csv`: Table I, book p. 352
- `data/chiu1983-table2-model-parameters.csv`: Table II, book p. 353
- `data/chiu1983-stated-results.csv`: the stated numerical results, each with
  the sentence it was read from

## Corrections

- 2026-11-19: meta.yaml called the seed of the moment-identity population "the volume and first page of the article". It is the year and the first page; the volume is 16.
- 2026-11-19: the Reuse section said "Three things on this page" generalise and then listed four. It now says four.
- 2026-11-19: the break table labelled the coarse shell row "BVP refined only to n = 80 instead of n = 640". The baseline ladder ends at n = 1280.
- 2026-12-23: the page put the first concave-down part of the published curve down to "initiator depletion". It is mainly monomer consumption, the cause the paper names on p. 353 for a curve with a switch; initiator decay adds a smaller part.
- 2026-12-23: the page said that "a prescribed critical conversion moves it one for one by construction". That is not true of the onset this page constructs: behind its switch the page's switched variant follows the published curve, so the constructed onset hardly moves with the switch. The comparison and its claim are removed.
- 2026-12-23: the Reuse section called eq. 26 "the same algebra as a Thiele-modulus effectiveness factor". It is the algebra of resistances in series; in a pellet diffusion and reaction run side by side, and at a large Thiele modulus the series form gives a much too low effectiveness factor.
- 2026-12-23: the page said that the marcher takes a temperature history "without modification". It does not: `march` evaluates the source at `t = 0` and `Chiu` fixes the constants at one temperature.
- 2026-12-23: the page said that the variant with a switch "settles the paper's own argument" of p. 353. It was run at 50 °C only; at 90 °C the published curve is concave down up to `x = 0.31` too, and only a later switch shows in the curvature.
- 2026-12-23: the Reuse section said "PMMA with AIBN". The paper does not name the initiator.
- 2026-12-23: the page left out the steepest-slope tangent because its tangent point lies at the edge of the page's conversion window. On a longer window the steepest point lies inside the curve; the reading is left out because it lies in the glass-effect region.
- 2027-01-01: the page called the second integration "a completely independent integration" and its onset residual a number that "prices the attracting manifold". The two routes start from the same state at `x = 0.02` and use the same rate functions, and the residual is the error of the integrations: it does not move with the resampling grid and it grows when one route runs at a tolerance of 1e-6.
- 2027-01-01: the Reuse section described `J4.2` as "fitted to a source's own printed tables" and `A3.2` as concerned with "which resistance is rate-controlling". `J4.2` runs the constants the paper prints and fits nothing; `A3.2` is penetration theory, the unsteady uptake during a fixed contact time.
- 2027-01-01: the opening said "checks the transcription and the code". The onsets check `k_t` against conversion and would show a factor of two in most of the printed constants. A factor 10 in `theta_p` moves them by less than 0.01, `k_d`, `k_t^0` and `k_p^0` times two with `theta_t` and `theta_p` halved change the times but not the onsets, and the molecular-weight equations do not enter at all.
- 2027-01-01: the Reuse section gave 3.5347x as the gain "at the other end of the interval", as if 17.4057x belonged to the first end. 17.4057x belongs to the printed `T_gp` of 114 °C, inside the interval; the two ends give 3.6124x and 3.5347x.
