# F1.5: Vandu and Krishna, kLa per unit gas holdup in the churn-turbulent regime

C.O. Vandu and R. Krishna, "Volumetric mass transfer coefficients in slurry bubble
columns operating in the churn-turbulent flow regime", *Chem. Eng. Process.* **43**
987-995 (2004), [doi:10.1016/j.cep.2003.09.007](https://doi.org/10.1016/j.cep.2003.09.007).

Oxygen from air bubbled through a liquid dissolves at a rate set by kLa, the mass transfer
coefficient times the bubble surface per volume of the bubbly mixture. Vandu and Krishna
(Chem. Eng. Process. 43 (2004) 987-995) estimate it as kLa = eps_G P, with eps_G the volume
fraction of gas and P "practically independent" of the gas velocity U above
0.08 m/s and, for liquids without particles, proportional to Sc^(-1/3) (the Schmidt number
Sc is the kinematic viscosity of the liquid over the diffusivity of oxygen in it). **In the
six measured series read here (columns of 0.1 and 0.38 m) a straight line fitted to P indeed changes by at most
20 % <!-- claim: r3_delta_tellus_D0.38 --> of the mean P while U rises 3.6 <!-- claim: r3_U_ratio_water --> to
4.9 <!-- claim: r3_U_ratio_tellus_D0.38 --> times, but the authors' Sc^(-1/3) line misses the measured P of
the four liquids by -27 % <!-- claim: rule_miss_tetradecane --> (tetradecane) to +30 % <!-- claim: rule_miss_tellus --> (Tellus oil).**
Four liquids do not fix the exponent. The authors' silica slurries have a P up to
2.7 <!-- claim: slurry_reduction_max --> times lower than the pure liquid and a lower gas fraction too, so a
pure-liquid value does not hold for a slurry.

A correlation-and-data page; it calls no pymrm operator.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/vandu-krishna-2004-printed-numbers.csv` | Tables 1 to 3, the Fig. 2 and 3 caption values, as printed |
| `data/vandu-krishna-2004-vector.csv` | plotted values of Figs. 2b, 5, 7, 9 and 11, read from the PDF vector paths |
| `data/vandu-krishna-2004-fig2a-curves.csv` | the five drawn sensor-response curves of Fig. 2a |
| `data/vandu-krishna-2004-fig4c.csv`, `-fig8c.csv`, `-fig10f.csv` | kLa/eps_G against U, read from the 600 ppi bitmaps |
| `data/digitise.py`, `data/digitise_raster.py` | the extraction; take a local PDF path (the PDF is not stored) |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. Akita and Yoshida's constants
and Table II ranges are loaded from [F1.1](../F1.1-akita-yoshida-bubble-column/).

## Things to know before reusing this

- The rule's exponent is not pinned by the paper's data: the four plotted plateaus (read from the vector paths) give
  -0.409 <!-- claim: exp_free_slope --> ± 0.061 <!-- claim: exp_free_se --> on two
  degrees of freedom, the free slope differs from the paper's -1/3 by t = -1.24 <!-- claim: exp_t_vs_minus_third -->
  standard errors, and one liquid (Tellus oil, leverage 0.989 <!-- claim: exp_leverage_tellus -->)
  sets the slope. Schmidt number and viscosity correlate at 0.9925 <!-- claim: corr_lnSc_lnmu -->
  across the four liquids, so the data cannot tell them apart.
- No constant is printed as a number; the rule is given as drawn lines (Figures 5 and 9). Read from the drawn line of Figure 5 it is
  3.2045 <!-- claim: fig5_line_C --> 1/s, and it misses the plateaus by
  -27.4 % <!-- claim: rule_miss_tetradecane --> (tetradecane) to
  +29.6 % <!-- claim: rule_miss_tellus --> (Tellus oil). For
  another pure liquid it gives the order of magnitude: with the exponent held at -1/3, each of the four predicted from the other three
  is missed by -35 % <!-- claim: rule_loo_miss_tetradecane --> to +40 % <!-- claim: rule_loo_miss_tellus -->, and the
  95 % prediction interval is a factor 2.7 <!-- claim: rule_pred_factor_95 --> either way
  (3.4 <!-- claim: rule_free_pred_factor_95_min --> to 4.7 <!-- claim: rule_free_pred_factor_95_max --> around a line with a fitted exponent, within the Sc range of the four liquids).
  When the liquid is one of the four, use its measured plateau at the nearest column diameter: that of Tellus oil is
  1.34 <!-- claim: diam_ratio_tellus_038_over_010 --> times higher in the 0.38 m column than in the 0.1 m column.
- "Practically independent of U" holds in size for the series read here: P follows U to a power
  between -0.06 <!-- claim: r3_power_water --> and 0.12 <!-- claim: r3_power_tellus_D0.38 -->. The slope is still
  measurable: past the paper's threshold velocity,
  4 <!-- claim: r3_n_t_beyond_2 --> of the 6 <!-- claim: r3_n_series --> digitised series have
  a slope beyond two standard errors; their fitted line changes by
  +9.5 % <!-- claim: r3_delta_slurry25 --> to +19.7 % <!-- claim: r3_delta_tellus_D0.38 --> of the
  mean P between the lowest and the highest marker (paraffin oil
  +16.1 % <!-- claim: r3_delta_paraffin -->, Tellus oil in the smallest column
  +11.2 % <!-- claim: r3_delta_tellus_D0.10 -->). Tetradecane changes by
  +1.5 % <!-- claim: r3_delta_tetradecane -->. Water changes by
  -9.0 % <!-- claim: r3_delta_water --> and is undecided: t = -1.99 <!-- claim: r3_t_water -->
  on the fully visible markers, -2.16 <!-- claim: r3_t_water_partial --> with its two half-hidden
  markers read (5 <!-- claim: r3_n_t_beyond_2_partial --> of the 6 series beyond two standard
  errors then), and its slope is beyond two standard errors in
  42 % <!-- claim: r3_water_flip_frac --> of seeded redraws of the markers within the reading error.
- The size of the probe correction depends on how the record is evaluated. The logarithmic formula
  (van 't Riet 1979, eq. 2) between 30 and 90 % of saturation, applied to eq. 5 with the caption
  constants and no sensor model, returns 0.89 <!-- claim: probe_log_rate_min_wt --> to
  0.94 <!-- claim: probe_log_rate_max_wt --> of the corrected kLa_L for water and tetradecane,
  0.999 <!-- claim: probe_tellus37_log_rate_over_kLaL --> for Tellus oil and 0.998 <!-- claim: probe_water14_es0136_log_rate_over_kLaL -->
  to 1.000 <!-- claim: probe_water14_es0213_log_rate_over_kLaL --> for the two water slurries of Figure 3b (with the sensor constant of water; the paper gives none for a slurry). One
  exponential fitted to the whole curve, its first moment or its half time returns
  0.56 <!-- claim: probe_rate_min_wt --> to 0.73 <!-- claim: probe_rate_max_wt_nodead --> for water and tetradecane,
  0.82 <!-- claim: probe_rate_min_wt_deadtime --> to 0.88 <!-- claim: probe_rate_max_wt --> with a fitted dead time. The paper
  calls the correction "small in all the experiments".
- C carries 1/s and comes from the 0.1 m column with pure liquids and ambient air. For the silica slurries
  multiply P (not kLa) by the ratio of R6: water 0.55 <!-- claim: slurry_ratio_water_es0.136 --> at 13.6 vol% and
  0.37 <!-- claim: slurry_ratio_water_es0.213 --> at 21.3 vol%, tetradecane
  0.87 <!-- claim: slurry_ratio_tetradecane_es0.045 --> at 4.5 vol% to 0.47 <!-- claim: slurry_ratio_tetradecane_es0.250 --> at 25 vol%
  (particle volume in the gas-free slurry, liquid-filled pores included, p. 988). The water slurries were
  measured only up to about 0.25 m/s (13.6 vol%) and 0.17 m/s (21.3 vol%). Then use the gas holdup measured in the
  slurry. It is lower than in the pure liquid too (4.5 vol% in tetradecane by less than 10 %), by another factor that changes with U (Figures 6a and 6d).

## Corrections

- 2026-12-27: said in this README "use the gas holdup of the slurry, which is lower too" and put the ratios of P (water
  0.55 <!-- claim: slurry_ratio_water_es0.136 --> and 0.37 <!-- claim: slurry_ratio_water_es0.213 -->) behind it as if they were ratios of the
  holdup. The holdup has other ratios, which change with U.
- 2026-12-27: gave the prediction interval, a factor 2.7 <!-- claim: rule_pred_factor_95 -->, without its condition: the exponent is
  exactly -1/3. With a fitted exponent it is 3.4 <!-- claim: rule_free_pred_factor_95_min --> to 4.7 <!-- claim: rule_free_pred_factor_95_max -->.
- 2026-12-27: gave the misses of the rule for water in the 0.15 to 0.63 m columns as if the column diameter caused them. The rule
  misses water by -12 % <!-- claim: rule_miss_water --> in the 0.1 m column already.
- 2026-12-27: `dead_time_fit` returned its starting value on a record well below 0.5/ks; it now stops with an error.
- 2026-12-23: said that "An uncorrected evaluation would return" 0.56 <!-- claim: probe_rate_min_wt --> to 0.88 <!-- claim: probe_rate_max_wt -->
  of the corrected value for water and tetradecane, over four conventions. The usual logarithmic formula was
  not among the four; it returns 0.89 <!-- claim: probe_log_rate_min_wt --> to 0.94 <!-- claim: probe_log_rate_max_wt --> between 30 and
  90 % of saturation. The size of the correction depends on the evaluation.
- 2026-12-23: said "carry the misses of R1 as the uncertainty otherwise" and "holds for these columns,
  spargers and ambient air only". The misses of R1 belong to liquids in the fit; a liquid left out is
  missed by -35 % <!-- claim: rule_loo_miss_tetradecane --> to +40 % <!-- claim: rule_loo_miss_tellus -->. The rule does not hold
  for the slurries in these columns, where P is up to 2.7 <!-- claim: slurry_reduction_max --> times lower than in the pure liquid.
- 2026-12-23: said "The drawn line, the only printed form of the rule". Figure 9 draws a second line of
  the same slope, at 0.72 <!-- claim: fig9_C_over_fig5_C --> times the constant of Figure 5.
- 2026-12-23: said that "From 0.1 to 0.63 m the water" plateau rises by a factor 1.106 <!-- claim: diam_ratio_water_063_over_010 -->, without naming the sparger, which
  changes too (spider in the 0.63 m column, sieve plates in the others). Over the three sieve-plate columns
  the factor is 1.023 <!-- claim: diam_ratio_water_038_over_010 -->.
