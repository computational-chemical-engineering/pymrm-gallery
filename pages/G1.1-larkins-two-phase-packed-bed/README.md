# G1.1: Larkins two-phase concurrent flow in packed beds

**Source.** Larkins, R. P., White, R. R. and Jeffrey, D. W. (1961),
*Two-Phase Concurrent Flow in Packed Beds*, AIChE Journal **7**(2) 231–239,
[doi:10.1002/aic.690070213](https://doi.org/10.1002/aic.690070213). Read on
300 ppi renders, the scan's native resolution. Book page = PDF page + 230.
**PDF page 1 opens with the previous article's nomenclature**; Larkins et al.
start below the rule on the same page.

**To predict the pressure drop of a packed bed with gas and liquid flowing down
together, the paper takes the densities of a whole section at the mean of its two
end pressures; solving the same column with pymrm shows what that shortcut costs.**
It is exact for one phase in horizontal flow, and for air and water on 3/8-in.
Raschig rings from 90 psig one section is
0.332 % <!-- claim: two_phase_recipe_rel_error_4ft --> wrong in the pressure drop over 4 ft and
1 % wrong at 5.60 <!-- claim: two_phase_recipe_1pct_length_ft --> ft. The 1 % length shrinks
with the inlet pressure: with each of the paper's six two-phase runs started at its
mid-column pressure it lies between 3.1 <!-- claim: one_section_1pct_own_pressure_run63_ft --> and
24 <!-- claim: one_section_1pct_own_pressure_run86_ft --> ft, though 4 <!-- claim: own_pressure_beds_ending_below_atmosphere --> of these 6 beds
would end at less than atmospheric pressure. All of this is small beside the correlation itself, whose printed
standard deviation is 13 % in the friction loss of systems that do not foam or have a foam breaker added. The authors'
own worked example (Table 3 to Table 4) is redone cell by cell and closes on seven
of its eight runs, not on run 5.

- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`Larkins` for the printed constants and Eqs. (17)–(23),
  `recover_mu_air`, `Column`, the pymrm column `ColumnFV` and its extrapolated
  outlet pressure `fv_richardson_outlet`, the quadrature check `quad_outlet`, the paper's sectional recipe `recipe_outlet`, the hand-written
  `backward_euler_march` and the root `threshold_length`), tested by
  `test_model.py`.
- **Runtime:** about 35 seconds.
- `data/`: Table 3 (measured), Table 4 (the authors' arithmetic) and every
  printed constant with its book page, and nine readings of the drawn Eq. (23)
  curve, each with a provenance sidecar.

## Why this paper got a page

It prints a **worked example**. Table 3 (book p. 234) is eight runs of measured
two-phase data on ⅜-in. Raschig rings; Table 4 (book p. 235) is the authors'
own arithmetic on the identically numbered rows. Every constant that turns one
into the other is printed in the nine pages, except the atmospheric pressure and
the air viscosity at the run temperatures. The page takes the standard atmosphere for the
first and recovers the second from Table 4, so the chain can be redone cell by
cell.

## What the page establishes

| | |
|---|---|
| liquid Reynolds column reproduced | 0.174 <!-- claim: re_liquid_max_rel_error_pct --> % worst, 0.147 <!-- claim: re_liquid_rms_rel_error_pct --> % r.m.s. |
| δ_l (Ergun, α = 266, β = 2.33) | 0.218 <!-- claim: delta_l_max_rel_error_pct --> % worst, 0.176 <!-- claim: delta_l_rms_rel_error_pct --> % r.m.s. |
| δ_g | 0.416 <!-- claim: delta_g_max_rel_error_pct --> % worst |
| δ_lg (a measurement, corrected by two densities) | 0.639 <!-- claim: delta_lg_max_rel_error_pct --> % worst, 0.260 <!-- claim: delta_lg_rms_rel_error_pct --> % r.m.s. |
| **run 5 does not close** | **-5.99 <!-- claim: run5_delta_lg_rel_error_pct --> %**, an inconsistency between the paper's two tables |
| air viscosity recovered, linear in T | 0.0259 <!-- claim: mu_air_linear_fit_max_resid_pct --> % worst residual over seven rows |
| that line extrapolated to Table 2's own 80 °F | 0.819 <!-- claim: mu_air_at_80F_vs_table2_pct --> % from the printed 0.0192 cP (0.672 <!-- claim: mu_air_at_80F_offset_corrected_vs_table2_pct --> % once the offset measured on the liquid rows is divided out) |
| average-pressure claim, one phase, horizontal (run 160's air, up to 2 ft from 90 psig) | exact: proved, and at round-off on the page (below 1e-11 <!-- claim: gas_horizontal_arith_mean_max_rel_error -->) |
| the same with the geometric mean of the same terminals | 1.12e-05 <!-- claim: gas_horizontal_geom_mean_max_rel_error --> |
| one-section recipe over a 4 ft bed from 90 psig, two phases | 0.332 % <!-- claim: two_phase_recipe_rel_error_4ft --> on the pressure drop |
| bed length at which it reaches 1 %, **root-found**, each two-phase run started at its own average pressure in Table 3, read here as the pressure in the middle of the column (the taps are in its central portion, book p. 234; Table 3 prints no inlet pressure) | 3.1 <!-- claim: one_section_1pct_own_pressure_run63_ft --> ft (run 63), 3.4 <!-- claim: one_section_1pct_own_pressure_run28_ft --> (28), 5.0 <!-- claim: one_section_1pct_own_pressure_run57_ft --> (57), 5.1 <!-- claim: one_section_1pct_own_pressure_run90_ft --> (90), 6.0 <!-- claim: one_section_1pct_own_pressure_run23_ft --> (23), 24 <!-- claim: one_section_1pct_own_pressure_run86_ft --> (86); the last 4 <!-- claim: own_pressure_beds_ending_below_atmosphere --> end at less than atmospheric pressure: 13.8 <!-- claim: own_pressure_bed_outlet_psia_run57 --> psia (57), 8.0 <!-- claim: own_pressure_bed_outlet_psia_run90 --> (90), 12.2 <!-- claim: own_pressure_bed_outlet_psia_run23 --> (23), 6.3 <!-- claim: own_pressure_bed_outlet_psia_run86 --> (86) |
| one section over a 7 ft bed whose end pressures average to Table 3's value | 2.3 <!-- claim: one_section_7ft_centred_error_pct_run63 --> % (run 63), 1.7 <!-- claim: one_section_7ft_centred_error_pct_run28 --> (28), 0.64 <!-- claim: one_section_7ft_centred_error_pct_run57 --> (57), 0.50 <!-- claim: one_section_7ft_centred_error_pct_run23 --> (23), 0.34 <!-- claim: one_section_7ft_centred_error_pct_run90 --> (90), 0.01 <!-- claim: one_section_7ft_centred_error_pct_run86 --> (86); 2 <!-- claim: one_section_7ft_centred_runs_above_1pct --> of the 6 more than 1 % wrong |
| the same length from the 90 psig equipment limit, run 63 (largest friction loss) | 5.6012 <!-- claim: two_phase_recipe_1pct_length_ft --> ft |
| the other two-phase rows from 90 psig | up to 466.9537 <!-- claim: two_phase_recipe_1pct_length_max_ft --> ft; 1 <!-- claim: two_phase_recipe_1pct_runs_inside_experimental_column --> of the 6 inside the 7 ft column |
| the same lengths by quadrature instead of pymrm | equal to below 1e-5 <!-- claim: one_section_1pct_lengths_fv_vs_quadrature_rel --> |
| the correlation's 13 % standard deviation, run 63 from 90 psig | moves the 1 % length between 4.95 <!-- claim: one_section_1pct_length_scatter_short_ft --> and 6.34 <!-- claim: one_section_1pct_length_scatter_long_ft --> ft and the drop over 4 ft between 35.1 <!-- claim: drop_4ft_scatter_low_psi --> and 46.1 <!-- claim: drop_4ft_scatter_high_psi --> psi |
| the whole 7 ft column from 90 psig | one section 2.75 <!-- claim: one_section_error_7ft_pct --> % wrong, two 0.96 <!-- claim: two_section_error_7ft_pct --> % |
| sectional march, observed order | 1.9999 <!-- claim: sectioning_observed_order --> (the midpoint rule, second order) |
| pymrm finite volumes with the `{"outflow": True}` outlet, error at 1600 cells | 3.78e-05 <!-- claim: fv_rel_error_at_n_fine --> (first order, observed 1.0003 <!-- claim: fv_observed_order -->) |
| its Richardson pair (800, 1600) against the adaptive quadrature | 1.47e-08 <!-- claim: fv_extrapolated_vs_quadrature_rel --> relative, 5.35 <!-- claim: fv_extrap_orders_below_recipe --> orders below the recipe error; the remainder is O(h²), observed order 2.00 <!-- claim: fv_richardson_remainder_order --> (the smaller zero-gradient remainders come from a cancellation of errors of opposite sign) |
| the outflow solve against a hand-written backward-Euler march, and its own discrete balance | both below 1e-10 <!-- claim: fv_outflow_vs_hand_march_rel --> |
| a zero-gradient outlet instead | folded into the flux as (9 P_N − P_{N−1})/8, last step shortened to 8/9 of h; its face value lands on the outflow solve to O(h²); its last cell is 3.84 <!-- claim: cbv_over_upwind_face_outlet_error_ratio -->× closer by a cancellation, and a balance written on it fails, by 1.2e-3 <!-- claim: zg_lastcell_balance_gap_n100 --> of the pressure drop at 100 cells (pitfall P8) |

## The run-5 discrepancy, stated and not repaired

Run 5 has no gas, so R_l = 100 %, so Eq. (21)'s mixture density equals the
liquid density and the manometer correction of book p. 236 cancels exactly:
Eq. (20) reduces to δ_lg = ΔP/ΔL. **Table 3 prints `2.321`; Table 4 prints
`2.469`.** The run's liquid rate is corroborated twice inside Table 4, and the
same procedure closes the other seven rows, run 160 included, at
+0.134 <!-- claim: run160_delta_lg_rel_error_pct --> %.

**Run 160 is the mirror single-phase row, not the same reduction with the
phases swapped.** With R_l = 0 nothing cancels: the manometer correction still
applies in full and Eq. (21) still contributes ρ_g, and dropping the correction
alone would move that row by +22.29 <!-- claim: run160_manometer_correction_worth_pct --> %.

**Both readings are weighed on the paper's own scale.** Taking Table 3's cell
makes the two-phase parameter 0.9408 <!-- claim: run5_two_phase_parameter_from_table3 -->,
-5.92 <!-- claim: run5_parameter_gap_from_unity_pct --> % off the unity the
paper says the parameter approaches as χ → ∞; the paper's own scatter for its
correlation is a 13 % standard deviation, and run 160 at χ → 0 is itself
+0.90 <!-- claim: run160_parameter_off_unity_pct --> % off unity. Against it,
run 5's 2.469 sits 0.081 <!-- claim: run5_vs_ergun_pct --> % from Ergun's δ_l,
11.5 <!-- claim: run5_closer_factor --> times closer than run 160's
0.93 <!-- claim: run160_vs_ergun_pct --> %. That second arm is the same
statistic as the first (with no gas, |δ_lg/δ_l − 1| *is* the parameter minus
one), and against a 13 % scatter alone a 0.081 % residual is the more probable
of the two; it is evidence only under the hypothesis that Table 4's cell was
back-computed from Eq. (17). The paper also prints the accuracy of its observations, `3 %` for the rotameters and better than `0.5 %` for most manometer readings (book p. 234). A liquid rate `3 %` lower gives a δ_l near the measured cell, as the notebook prints. **The page does not choose.**

## A second printed discrepancy: Eq. (23) is printed twice

Book p. 237 prints the liquid-saturation fit with constant term −0.774 as the
typeset equation and −0.744 inside Figure 7 on the facing column. The difference
is worth 7.15 <!-- claim: eq23_fig7_constant_worth_pct --> % in R_l. Against the
six Table 4 rows inside the declared range the Figure 7 reading is better in
r.m.s. (18.33 <!-- claim: eq23_fig7_rms_dev_pct --> % against
19.55 <!-- claim: eq23_rms_dev_pct --> %) and worse on the paper's own "within
20 %" count. The drawn curves favour −0.744 but do not settle it: the paper says
they were constructed from these equations, and at χ = 1 the liquid-saturation
curves of Figures 3, 5 and 7 pass through log₁₀ R_l =
-0.745 <!-- claim: eq23_drawn_curve_log_at_chi1 --> in the mean. Over χ = 1 and 10 they lie
0.011 <!-- claim: eq23_drawn_minus_fig7_rms_decade --> decade from the Figure 7 reading and
0.035 <!-- claim: eq23_drawn_minus_typeset_rms_decade --> from the typeset one, with a reading
error of about one hundredth of a decade; at χ = 0.1 they lie
0.058 <!-- claim: eq23_drawn_minus_fig7_at_chi01_decade --> decade above the Figure 7
form, and further above the typeset one. The packed-bed curve of Figure 9 agrees
with them. The curve of Figure 4, marked as defined by Eqs. (22) and (23), does
not: at χ = 1 it passes below both forms. The column is computed with the typeset
constant; with the other one the 1 % length from 90 psig becomes
5.606 <!-- claim: one_section_1pct_length_fig7_run63_ft --> ft for run 63 and
451 <!-- claim: one_section_1pct_length_fig7_run86_ft --> ft for run 86. Both readings put the ceiling below a
full column (0.7730 <!-- claim: eq23_fig7_ceiling_liquid_saturation --> and
0.7214 <!-- claim: eq23_ceiling_liquid_saturation -->).

The sphere constant of Eq. (17) is printed twice as well: 118.2 in the text (book
p. 236) and 118.5 inside Figure 2, 0.25 <!-- claim: sphere_alpha_figure2_vs_text_pct --> %
apart.

## Fit versus test

Eqs. (22) and (23) were fitted to the body of data these eight rows are a
sample of, so comparing them here is a **goodness of fit, not a test**. Eq. (22)
beats the best single constant by 4.05 <!-- claim: eq22_gain_over_bestconst -->×
in log units over eight rows; two of those rows are the χ limits where it
returns 1 for any constants, and on the six that discriminate the gain is
2.48 <!-- claim: eq22_free_rows_gain_over_bestconst -->× and the r.m.s.
14.79 <!-- claim: eq22_free_rows_rms_dev_pct --> %, the figure to set beside the
paper's own 13 %. Eq. (23)'s best-constant null is
117.9 <!-- claim: eq23_null_bestconst_rms_dev_pct --> % r.m.s.

## Scope

No data point is digitised; the 600+ points behind the correlations are not
tabulated. Reference 4, Larkins's 1959 thesis, is not on disk. The column is a
design calculation, validated against three independent routes rather than a
measurement. Run 63 gives the shortest 1 % length of the six at the 90 psig
equipment limit; a lower inlet pressure gives a shorter one
(3.4 <!-- claim: one_section_1pct_own_pressure_run28_ft --> ft for run 28 from its 30 psig). The price of the shortcut does not
need pymrm: a quadrature gives the same numbers. The correlations hold for
**nonfoaming systems, or foaming ones with a foam breaker added**: for foaming ones
without it the paper finds the two-phase parameter up to five times the predicted
value (book p. 238).

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/G1.1-larkins-two-phase-packed-bed/index.py   # after editing index.py
python scripts/run_kernels.py pages/G1.1-larkins-two-phase-packed-bed
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/G1.1-larkins-two-phase-packed-bed/test_model.py
```

## Corrections

- 2026-10-30: stated that neither extremum of the two correlations was sampled
  off a grid. Eq. (22)'s maximum was the scan point itself: the scan landed
  exactly on χ = 1, where the difference is zero, and the code fell back to the
  sampled maximum. The scan now brackets the root and `brentq` finds it; the
  value is unchanged (χ = 1, Eq. (22) maximum 4.2133 <!-- claim: eq22_max_parameter -->).
- 2026-10-30: stated that z(P) by adaptive quadrature is inverted by bisection.
  It is inverted by `brentq`.
- 2026-10-30: the sectional recipe did not check that its fixed point
  converged, and at the upper end of run 86's root bracket (0.97 of the choking
  length) it had not. That evaluation only fixed the sign at the bracket end,
  so no published number changed (466.9537 <!-- claim: two_phase_recipe_1pct_length_max_ft --> ft);
  the recipe now raises when it does not converge, and the bracket is widened
  from short beds through converged evaluations only.
- 2026-10-30: nine numbers were labelled structural, that is not movable by
  any defect, four of them because "nothing transcribed on this page enters
  it". Eight of those labels were false: each of the eight moves past its check
  under an injected defect (a misread table cell or constant, a mis-paired
  grid). The ninth, Eq. (22)'s argmax, was held at exactly 1 by the scan
  fallback of the first correction, so no row could move it then; with the
  root found by `brentq` a looser root tolerance moves it. Every claim now has
  a break row that fails its check.
- 2026-12-23: stated "run 63
  is the extreme row, so the 1 % length is a worst case." It is the shortest of the
  six only when all start at the 90 psig equipment limit. The length falls with the
  inlet pressure: from their own average pressures the six runs reach 1 % at
  3.1 <!-- claim: one_section_1pct_own_pressure_run63_ft --> to 24 <!-- claim: one_section_1pct_own_pressure_run86_ft --> ft,
  4 <!-- claim: own_pressure_beds_ending_below_atmosphere --> of them (runs 57, 23, 90 and 86) only with an outlet at less than atmospheric pressure.
  The same README also counted the lengths from 90 psig "inside the 40 ft reactor"; that
  count is dropped, because 90 psig is not that reactor's inlet pressure.
- 2026-12-23: stated that pymrm prices the shortcut ("solves the column with pymrm to
  price the shortcut the paper's design procedure rests on"), while every recipe
  error and 1 % length was measured against an adaptive quadrature. They are measured
  against the pymrm column, extrapolated from three grids, and the quadrature is the
  check; every printed digit is the same by both routes
  (below 1e-5 <!-- claim: one_section_1pct_lengths_fv_vs_quadrature_rel --> apart).
- 2026-12-23: stated that "the page adopts neither" constant of Eq. (23) and that the
  paper's printed data cannot settle it. The column uses the typeset one, and the
  curves drawn in Figures 3, 5 and 7 favour the one inside Figure 7.
- 2026-12-26: said of upflow "change the sign of the $\rho_m$ term in `Column.dPdz`". The
  recipe functions carried their own sign of the static head, so with that change alone the
  recipe error and the threshold length compared two different columns. The sign is one
  keyword of `Column` (`upflow=True`), used by `dPdz` and by `recipe_outlet`; it is untested
  against data.
- 2026-12-26: said that "`G1.7` (Wammes) is the high-pressure alternative and `G1.8` the partial-wetting one" for a hold-up closure instead of Eq. (23). The hold-up of `G1.7` depends on the pressure gradient and the gas density, which `Larkins.f23` does not receive, and `G1.8` has no liquid hold-up closure. A correlation of χ alone replaces `f23`; another one changes `Column.state`.
- 2026-12-26: said that the paper "states two consistency checks the data must satisfy", attributed to the data of Figure 7 and not to Eq. (23). The paper says that the correlation of liquid saturation must also conform to consistency checks, and finds both met by the data of Figure 7. Eq. (23) meets the limit R_l → 0 and not R_l → 1.
- 2026-12-26: said "Every constant that turns one into the other is printed somewhere in the nine pages". The atmospheric pressure and the air viscosity at the run temperatures are not; the page takes the first and recovers the second from the air Reynolds column of Table 4, which therefore cannot test it.
- 2026-12-26: said that the authors "measured both, over eight fluid systems and four packings". Eight systems and four packings are those of the pressure-drop summary; no liquid saturation was obtained for the hydrocarbon systems (book p. 237), and the paper shows saturation data by packing for the two 3/8-in. packings only.
- 2026-12-26: said that the constants file carries both constants of Eq. (23) because the page adopts neither. The page's column uses the typeset constant of Eq. (23).
- 2026-12-26: said "None of the four is on disk". Ergun (1952) is on disk and is read on `A1.1`; the other three were not consulted. Ergun takes the superficial velocity in his equation at the average pressure (his p. 94), so the use of an average pressure for one phase is older than the paper.
- 2026-12-26: said that the number of sections "follows from one number". Twice the sections give a quarter of the error only once the sections are short enough, and near the length at which the pressure runs out that takes more sections.
- 2026-12-26: said "The drawn curves decide the constant term as far as they can be read". The curves of Figures 3, 5, 7 and 9 favour −0.744 but do not settle it, and the curve of Figure 4 passes below both forms at χ = 1.
- 2026-12-26: said that the recovered air viscosities were evidence about air. They come from the authors' arithmetic and show what the authors used.
- 2026-12-26: said "Figures 2-9 are correlation plots whose curves are the printed equations". The broken curves of Figure 9 are Lockhart and Martinelli's for open pipes.
