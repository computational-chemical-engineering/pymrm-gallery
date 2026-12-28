# C2.1: Steam methane reforming, the Xu-Froment intrinsic kinetics

Many steam-reformer models use the three rate equations of Xu and Froment (1989),
which this page rebuilds from the printed tables and solves for the isothermal
laboratory bed. **With nothing fitted here, they reproduce the paper's 61 <!-- claim: n_measurements --> plotted
measurements of conversion at 773 to 848 K, 10 bar, H₂O/CH₄ = 3 and H₂/CH₄ = 1.25 to
0.0017 <!-- claim: mad_conversion --> on average, 2.7 <!-- claim: mad_rel_mean_pct --> % of the mean measured conversion.** These runs are among those
the constants were estimated from, so the agreement tests the solution and would show a
gross misreading of most constants; it does not test the law beyond its data. It hardly sees
the adsorption constants of H₂ and CO: a factor of two in either changes the 0.0017 by about
0.0003 <!-- claim: mad_shift_factor2_KCO_KH2_max --> or less. The equilibrium constants are not printed in the paper and come from a
correlation.

- **Structures:** `S1` (0D/1D reaction network), `S2` (plug flow with reaction)
- **Reference:** Xu & Froment (1989), AIChE J 35(1) 88-96, doi:10.1002/aic.690350109
- **Runtime:** about 16 s
- **Files:** `index.py` (the page, paired with `index.ipynb`), `model.py`
  (`XuFroment` kinetics, `SteamReformer` plug flow, the Radau reference and the
  round trip), `test_model.py`

## Agreement

0.0017 <!-- claim: mad_conversion --> mean absolute deviation in conversion over
61 digitised measurements at four temperatures (773-848 K), worst point
0.0058 <!-- claim: max_dev_conversion -->, which is
2.7 <!-- claim: mad_rel_mean_pct --> % of the mean measured conversion
(8.3 <!-- claim: mad_rel_773K_pct --> % at 773 K, where the conversions are small, and
1.5 <!-- claim: mad_rel_848K_pct --> % at 848 K). The
digitisation error is about 0.0006 <!-- claim: digitisation_error_conversion -->. **Nothing was fitted**: the
preexponential factors are Table 6 and the energies Table 5, as printed.

The model is biased high, and the bias in methane conversion grows with space
time. At 823 and 848 K a 5 % shift in the equilibrium constants moves the
predictions at the long-space-time measurements by
0.0025 <!-- claim: k_halfspan_long_823K --> and
0.0035 <!-- claim: k_halfspan_long_848K -->, the size of the bias there
(0.0035 <!-- claim: bias_long_823K --> and 0.0023 <!-- claim: bias_long_848K -->);
the equilibrium constants are the one ingredient that does not come from this
paper. A 5 % error in them could account for most of the bias at 823 K and all of it at
848 K, but the paper's own curves in Figure 2 also run above the markers at these space
times, above all of them at 773 and 798 K, most at 823 K and the last one at 848 K, so the
cause is not established. At 773 and 798 K the same shift moves them by only
0.0005 <!-- claim: k_halfspan_long_773K --> and
0.0014 <!-- claim: k_halfspan_long_798K --> against biases of
0.0028 <!-- claim: bias_long_773K --> and 0.0039 <!-- claim: bias_long_798K -->,
so there a 5 % error is not enough.

Against equilibrium constants from NIST data the correlation is
5.0 <!-- claim: K1_over_nist_min_pct --> to 5.3 <!-- claim: K1_over_nist_max_pct --> % high in K1 and
2.0 <!-- claim: K2_over_nist_min_pct --> to 2.2 <!-- claim: K2_over_nist_max_pct --> % high in K2 at 773 to 848 K. With the
NIST constants the mean deviation is 0.0013 <!-- claim: mad_conversion_nist -->, and the bias at long space
time is 0.0023 <!-- claim: bias_long_nist_773K -->, 0.0026 <!-- claim: bias_long_nist_798K -->,
0.0013 <!-- claim: bias_long_nist_823K --> and -0.0008 <!-- claim: bias_long_nist_848K --> at 773, 798, 823 and 848 K.

The computed approach to equilibrium of the water-gas shift, V(II), is a value of the
law. At 798 to 848 K the measured conversions give a V(II) with median
1.01 <!-- claim: v2_measured_median -->, the law
0.90 <!-- claim: v2_law_median -->: the measurements put the shift closer to
equilibrium than the law does. This holds for the median and for a K2 within 5 % of the
one used here; single markers scatter widely around 1.

The discretisation does not enter: first-order upwind on 1000 cells meets an
independent Radau integration of the same ODEs to
4.1e-5 <!-- claim: disc_error_max_n1000 --> at the measured points,
2.4 <!-- claim: disc_error_share_of_mad_pct --> % of the mean deviation.

## Data

Two datasets of this page, both with provenance sidecars, and the NIST Shomate coefficients of
page `D3.8` (`nist-webbook-shomate.csv`).

`xu-froment-1989-parameters.csv`: Tables 5 and 6. **The PDF text layer mangles
most exponents** (`8.664 lo-'` for 8.664e-7), so these were read from a 600 dpi
render of journal page 94 and none was repaired by inference. The page reads the
CSV a second time as text, so the round trip scores every entry against the
precision it was printed with.

`xu-froment-1989-conversion.csv`: the experimental markers of Figures 2 and 3.
The plotted curves are the authors' own model and were deliberately not
extracted. The sidecar records the cross-figure pairing and carbon-closure
checks of the two independent digitisations.

## A summary that cannot see the error it is meant to catch

The worst per-row round-trip deviation is
1.4432 <!-- claim: param_round_trip_worst_pct --> %. It is a `max()` over seven
rows, 5 <!-- claim: param_round_trip_rows_over_precision --> of which deviate by more
than their printed digits allow. The offset is common to all rows: if R T_ref is
slightly smaller (for example R = 8.312 instead of 8.314 J/(mol K); the paper prints no
R) all seven are inside their rounding, with a worst ratio of
0.36 <!-- claim: param_round_trip_worst_ratio_R8312 -->. A single-digit slip below this
offset leaves the maximum unchanged; a transposition in `k3`, the row
that sets the maximum, moves it down. Dividing each row by its own printed
precision and summing the seven ratios
(10.438 <!-- claim: param_round_trip_ratio_sum -->) gives a statistic every row
reaches: it fails its check for every injected slip except a one-unit change in
the fourth figure of `k1`'s A, which no round trip built from these digits can
resolve. Compare the sum, not the max, or compute with R = 8.312 and look for a ratio
above 1. The notebook's break table has every row.

## Three traps in this paper

1. **Split reference temperature.** T_ref = 648 K for k1, k2, k3, K_CO, K_H2 but
   **823 K** for K_CH4 and K_H2O. Forcing 648 K on all seven puts K_CH4 out by a
   factor of 0.221 <!-- claim: tref_slip_factor_K_CH4 --> and K_H2O by
   33 <!-- claim: tref_slip_factor_K_H2O -->.
2. **Three activity levels.** Tables 5 and 6 are the *steam-reforming reference*
   level (partially deactivated catalyst), which is what the Figure 2/3 data are,
   so no correction. Multiply the rate coefficients by **1.225** to reproduce the
   paper's Figures 4 and 5, and by **2.246** for fresh catalyst. **Neither factor
   is validated here**: the runs they belong to have a CO₂/H₂ feed, which the same
   three rate equations describe but this page does not solve. The page executes them
   and says so.
3. **No K_CO2 term.** It was never statistically significant and correctly has
   no term in the denominator. Adding one silently changes the model.

Also: the paper does not tabulate the equilibrium constants K1, K2, K3 at all.
They must come from elsewhere; the notebook checks the correlation it uses
against the paper's own Table 7 reaction enthalpies (worst
1.93 <!-- claim: equilibrium_vs_table7_worst_pct --> %). **That check compares
slopes only.** A +1 slip in either intercept multiplies that K by e at every
temperature and leaves it unchanged. What catches it is the comparison against
the 61 measurements, where both slips fail every deviation claim, and the comparison with NIST data.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/C2.1-xu-froment-smr/index.py   # after editing index.py
python scripts/run_kernels.py pages/C2.1-xu-froment-smr
GALLERY_OFFLINE=1 python -m pytest -q pages/C2.1-xu-froment-smr/test_model.py
```

No PDF is needed to rebuild: both datasets are committed CSVs. To regenerate the
digitised dataset you need your own lawfully obtained copy of the PDF (it is not
in the repository, and must not be):

```bash
python pages/C2.1-xu-froment-smr/extract_figures.py ~/papers/pymrm-gallery/"Xu1989-methane-steam-reforming-kinetics-AIChEJ35-88.pdf"
```

That script is deterministic (the candidate indices that survived the visual
audit are constants in it) and re-runs the monotonicity, cross-figure pairing
and carbon-closure checks, exiting non-zero if any of them fails.

## Corrections

- 2026-11-02: said the discretisation error at 1000 cells is 2.1e-5, 1 % of the
  mean deviation from the data. That was one point (x_CH4 at 848 K, W/F = 0.40),
  estimated from the grid ladder; against an independent Radau integration at
  every measured point it is 4.1e-5 <!-- claim: disc_error_max_n1000 -->, 2.4 <!-- claim: disc_error_share_of_mad_pct -->
  % of the mean deviation.
- 2026-11-02: said a 5 % shift in the equilibrium constants moves the
  long-space-time predictions by 0.0026 to 0.0039, the size of the bias, so the
  residual there cannot be charged to the kinetics. That was computed at 823 and
  848 K only, at W/F = 0.35, on a coarser grid than the model it was compared
  with. At the measured points the shift is the size of the bias at 823 and 848 K, but at 773 and 798 K
  the shift is 0.0005 <!-- claim: k_halfspan_long_773K --> and 0.0014 <!-- claim: k_halfspan_long_798K -->
  against biases of 0.0028 <!-- claim: bias_long_773K -->
  and 0.0039 <!-- claim: bias_long_798K -->.
- 2026-11-02: said reactions I and III are 85-97 % of the way to equilibrium at
  the longest space times. Those are the 848 K values of reaction I between W/F = 0.28 and
  0.45; at the measured points above W/F = 0.28, beta is 0.57 <!-- claim: beta_I_long_min -->
  to 0.90 <!-- claim: beta_I_long_max --> for
  reaction I and 0.45 <!-- claim: beta_III_long_min --> to 0.88 <!-- claim: beta_III_long_max -->
  for reaction III.
- 2026-11-02: printed the space times at which beta reaches 0.90 as the first
  point above 0.90 on a 200-point grid, late by more than the printed digit: 0.345, 0.432, 0.242 and
  0.327 are 0.343 <!-- claim: tau90_II_798K -->, 0.430 <!-- claim: tau90_I_823K -->,
  0.240 <!-- claim: tau90_II_823K --> and 0.326 <!-- claim: tau90_I_848K -->
  when root-found.
- 2026-11-02: printed beta at W/F = 0.45 as "the end of the measured range"; the
  last measurement is at 0.405 <!-- claim: W_F_measured_max -->, and 0.45 is the outlet of the computed bed.
- 2026-12-23: said the paper asserts from its V(II) plot, but never shows, that the
  water-gas shift equilibrates before the reforming reactions, and that it draws four
  curves and stops. Figure 6 of the paper plots the measured V(II) against space time,
  and Figure 5 of Part II plots all three ratios along a commercial tube.
- 2026-12-23: said the deviations of the Table 5 to Table 6 round trip come from the
  printed precision of the activation energies. 5 <!-- claim: param_round_trip_rows_over_precision -->
  of the 7 rows deviate by more than
  their printed digits allow; the offset is common to all rows and disappears if
  R T_ref is slightly smaller.
- 2026-12-23: said the residual at 823 and 848 K cannot be charged to the kinetics. A
  5 % error in the equilibrium constants could account for most or all of it, but the
  paper's own curves also run above most of the long-space-time markers at 823 K and above
  the last one at 848 K; the cause is not established.
- 2026-12-23: said the runs behind the factors 1.225 and 2.246 are different chemistry.
  They are the same three reactions with a CO₂/H₂ feed, which this page does not solve.
- 2026-12-23: said that one reference temperature for all seven parameters biases the
  temperature dependence. It multiplies K_CH4 and K_H2O by a constant factor.
- 2026-12-23: the parameter sidecar said that the factor 2.246 comes from extrapolating
  Figure 1. The paper finds it by least squares on experiments with fresh catalyst (p. 94).
- 2026-12-27: the opening said "so the agreement tests the transcription and the solution".
  It hardly tests two of the transcribed constants: K_H2 or K_CO wrong by a factor of two changes
  the mean deviation by about 0.0003 <!-- claim: mad_shift_factor2_KCO_KH2_max --> or less. It also gave the
  conditions of the runs without the hydrogen in the feed, H₂/CH₄ = 1.25.
- 2026-12-27: said "The equilibrium constants are the least tested ingredient" and compared
  their values with no independent source. The comparison with NIST data is now on the page (see Agreement).
- 2026-12-27: the advice for an industrial tube named temperature and pressure only. It
  left out the pellets: the effectiveness factors calculated in Part II are about 0.02.
- 2026-12-27: the advice for a non-isothermal tube left out that the class computes the rate and
  adsorption constants once, at the constructor's temperature; for the pellet it pointed to
  `D1.4`, whose effectiveness factor holds for one first-order reaction.
- 2026-12-27: listed a related page `C2.6`, which does not exist, and said that the text layer
  "mangles every exponent"; a few, such as that of K_CO, are right.
