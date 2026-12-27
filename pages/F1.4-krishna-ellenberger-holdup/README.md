# F1.4: Krishna–Ellenberger two-bubble-class gas holdup: the level is right, gas independence is not supported

Large-bubble gas holdup in a churn-turbulent bubble column, from Krishna &
Ellenberger, *AIChE Journal* **42**(9) 2627–2634 (1996),
[doi:10.1002/aic.690420923](https://doi.org/10.1002/aic.690420923).

The page tests Eq. 19, a correlation containing no fluid property at all,
against the markers of the paper's Figure 11, and against the Wilkinson
correlation it replaced.

**In the column of Figure 11, with tetradecane, Eq. 19, fitted to the authors' own runs, gets the level of the large-bubble holdup
right: its mean absolute deviation from the 63 <!-- claim: n_points --> digitised markers is
13.8 % <!-- claim: eq19_mean_abs_dev -->, where Wilkinson, fitted to total
holdup, is 64 % <!-- claim: wilkinson_bias --> too high. The same figure does not support the independence of gas density. At low excess
velocities (superficial minus dense-phase gas velocity), where the marker shapes can be read,
the air and argon markers lie on average 21 % <!-- claim: air_argon_over_helium_reading_b_clear --> to
27 % <!-- claim: air_argon_over_helium_reading_a --> above the helium markers (two
eye readings, with and without the doubtful markers); Wilkinson requires 11 % <!-- claim: wilkinson_air_over_helium_labelled --> to
13 % <!-- claim: wilkinson_argon_over_helium_labelled --> there and Eq. 19 none. Four of the five helium markers <!-- claim: n_helium_below_window --> were
measured below the superficial velocity of 0.1 m/s from which Eq. 19 was fitted, so this is evidence
against gas independence near the start of its range, not a measured density exponent and not a test at higher velocity.**

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/krishna-ellenberger-1996-fig11.csv` | the marker positions digitised from Figure 11 |
| `data/krishna-ellenberger-1996-parameters.csv` | Table 2 properties, gas densities, Reilly's *B*, the Table 3 deviations |
| `data/krishna-ellenberger-1996-fig11-gas-labels.csv` | two eye readings of the gas of the low-velocity markers |
| `data/krishna-ellenberger-1996-table1-ranges.csv` | velocity ranges of the tetradecane runs and the largest column, Table 1 |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. Read
`krishna-ellenberger-1996-fig11.meta.yaml` before using the `gas` column: it
records a maintainer review of the extraction and the reason most rows are
deliberately left `unassigned`.

## Two things to know before reusing this

**This is a correlation, not a discretised model.** Eqs. 8, 19 and 20 are
algebra; no pymrm operator appears on the page, and the page says so. To reuse
`eq19`, `wilkinson` and `reilly_transition`, copy them with `morton` and the
dictionary `K`. Every argument is in SI; the parameters file is in mPa s and mN/m, and
`si_parameters` converts it. Do not use Eq. 19 for a concentrated slurry (`F2.3` has
the form for a high solids fraction) and do not use it at elevated pressure as it stands (`F2.4` has the
correction; Figure 11 does not show it: its SF₆ markers, near atmospheric pressure and below 0.1 m/s, deviate on average by
-5 % <!-- claim: sf6_over_eq19 --> from Eq. 19).

**The gas labels are incomplete on purpose.** The four series on Figure 11
differ only by marker shape, drawn as overlapping open outlines. Automatic shape
classification failed in the dense band and a review confirmed it, so only the
SF₆ group is labelled in the digitised file. This costs nothing for the test of the
level, since Eq. 19 has no gas-density term. The gas-density test uses the two eye
readings of the low-velocity markers, where the shapes can be read. The digitised file
also misses many overlapping markers in the dense band.

## Headline result

Eq. 19 sits through the 63 <!-- claim: n_points --> markers with a mean absolute deviation of
13.8 % <!-- claim: eq19_mean_abs_dev --> and a bias of +2.8 % <!-- claim: eq19_bias -->. For the
33 <!-- claim: n_in_window --> markers that are certainly inside the window it was fitted over the
deviation is 11.1 % <!-- claim: eq19_mean_abs_dev_in_window --> with a bias of
-2.1 % <!-- claim: eq19_bias_in_window -->; the other 30 <!-- claim: n_below_window --> deviate by
16.9 % <!-- claim: eq19_mean_abs_dev_below_window --> with a bias of +8.3 % <!-- claim: eq19_bias_below_window -->,
and include the 12 <!-- claim: n_sf6_outside_window --> SF₆ markers, whose runs stop below the
window (Table 1). Wilkinson, evaluated at the plotted
abscissa and air density, is biased high by 64 % <!-- claim: wilkinson_bias -->, and deviates
4.6 <!-- claim: wilkinson_over_eq19_mean_abs_dev --> times as far as Eq. 19.

Against Eq. 19, the helium markers with readable shapes lie at
-25 % <!-- claim: helium_over_eq19_reading_a --> in both readings, and air and argon at
-4 % <!-- claim: air_argon_over_eq19_reading_a --> and -6 % <!-- claim: air_argon_over_eq19_reading_b -->.
Without the markers that one reading calls only likely, air and argon still lie
21 % <!-- claim: air_argon_over_helium_reading_b_clear --> higher than helium.

The SF₆ markers can be compared only by extrapolation, because no other gas has a marker at
their velocities. They sit 11.7 % <!-- claim: sf6_excess_over_extrapolation --> above a free power
law fitted on the unlabelled markers as a mean of point ratios, and
10.0 % <!-- claim: sf6_excess_geometric --> as a geometric mean,
1.2 <!-- claim: sf6_excess_z_vs_zero --> standard errors from zero. Wilkinson's
fixed-velocity ratio is 5.9 % <!-- claim: sf6_wilkinson_excess_over_argon --> to
17.5 % <!-- claim: sf6_wilkinson_excess_over_helium --> there, depending on which light gas the
unlabelled markers are, so this weaker test cannot tell the two correlations apart.

## Corrections

- 2026-12-27: said that the authors "report that it depends on almost nothing", meaning the large-bubble holdup. They report that it
  is affected significantly by the column diameter.
- 2026-12-27: the opening called the mean absolute deviation the "mean deviation" and did not say that Eq. 19 was fitted to the
  authors' own runs and Wilkinson's correlation to total holdup.
- 2026-12-27: `models.yaml` said that Wilkinson's correlation "overpredicts the large-bubble holdup at every gas density". The page
  shows it for the gases of one figure, near atmospheric pressure.
- 2026-12-27: the Reuse section named a page `F1.6`, which does not exist, and left out the liquids of the data, the total holdup (where
  the two correlations do equally well), the limits of Eq. 8, and the transition velocity that `wilkinson` needs.
- 2026-12-22: said Eq. 19 is tested "against the figure it was fitted to". It was fitted to runs of all
  columns above 0.1 m/s; the 12 <!-- claim: n_sf6_outside_window --> SF₆ markers of Figure 11 are outside that range (Table 1).
- 2026-12-22: said "The figure cannot distinguish the two", meaning gas independence and
  Wilkinson's gas-density dependence. That holds for the SF₆ markers only. At equal excess
  velocity the air and argon markers lie on average 21 % <!-- claim: air_argon_over_helium_reading_b_clear --> to
  27 % <!-- claim: air_argon_over_helium_reading_a --> higher than the helium markers (two eye readings),
  so the figure speaks against gas independence.
- 2026-12-22: said that the paper's statement on gas density "rests on its full data set and its
  Figure 6, not on this figure". The paper cites Figure 11 for it (p. 2632); its Figure 6 shows
  the dense phase, where gas density does matter.
- 2026-12-22: advised "Use Eq. 19 there in preference to Wilkinson" for the slurry reactor model
  `F2.3`. That model has its own form of the closure, and in a column of its size Eq. 19 differs from it by
  -37 % <!-- claim: eq19_vs_f23_prefactor_large_column -->. At elevated pressure Eq. 19 needs the
  correction of Krishna and Sie (2000), a factor 2.3 <!-- claim: f24_holdup_factor_at_pressure --> in
  the holdup at the gas density of their reactor (`F2.4`).
- 2026-12-22: said that the three functions "take SI arguments, the dictionary of published
  constants and the parameters, and are standalone". They called two further functions, and read the
  viscosity in mPa s and the surface tension in mN/m. They now take SI values, and
  `wilkinson` needs `morton` beside it.
- 2026-11-03: said Wilkinson's gas-density dependence is "about six times larger than the
  measurements support" (`models.yaml`), and that it "is 2.6-3.5x larger than even that upper
  bound" (page). The comparison set Wilkinson's helium-to-SF₆ spread (old wording: "Wilkinson requires a
  helium-to-SF6 spread of 20 to 27 %") against the extrapolation as if the unlabelled markers were all helium. The SF₆ markers sit
  11.7 % <!-- claim: sf6_excess_over_extrapolation --> above the extrapolation, with a standard error of
  0.080 <!-- claim: sf6_log_excess_se --> in logs, and Wilkinson implies 5.9 % <!-- claim: sf6_wilkinson_excess_over_argon -->
  to 17.5 % <!-- claim: sf6_wilkinson_excess_over_helium --> if the unlabelled markers are one light
  gas throughout and the light-gas power law continues below the fitted range: the markers are inside that range, so the figure does not show Wilkinson's dependence to be exaggerated.
- 2026-11-03: said the SF₆ extrapolation bias of 7.7 % was "an upper bound on any real gas
  effect". It is a point estimate with no such property: stated as model over measured it is
  7.7 % <!-- claim: sf6_extrapolation_bias --> in absolute value, and as measured over extrapolated it is
  11.7 % <!-- claim: sf6_excess_over_extrapolation --> with a standard error of 0.080 <!-- claim: sf6_log_excess_se -->
  in logs.
- 2026-11-03: said the computed Reilly values "bracket the measured values" of Figure 6 (the
  dataset sidecar said it too). They do not at every gas: the argon dense-phase voidage read from
  Figure 6(a) is above the computed 0.1736 <!-- claim: reilly_eps_trans_argon -->. `F1.3` holds the reads.
- 2026-11-03: said "The 14 % scatter is a mixture of real experimental spread and digitisation error,
  and this page cannot separate the two." The sidecar's digitisation error moves the mean absolute
  deviation by only 0.11 % <!-- claim: digitisation_shift_mean_abs_dev --> (a shift in the percentage
  itself), so the scatter is the experiment's.
- 2026-11-03: gave as the reason the Wilkinson-to-Eq. 19 ratio is 4.6 <!-- claim: wilkinson_over_eq19_mean_abs_dev -->
  here and 7.8 <!-- claim: table3_eps_b_wilkinson_over_replacement --> in Table 3 that the paper's points
  "span six column diameters up to 0.63 m" (old wording: "its 1,735 points span six column
  diameters up to 0.63 m"). That is a conjecture, not a result of this page;
  `F1.3` works out the bias it would imply.
