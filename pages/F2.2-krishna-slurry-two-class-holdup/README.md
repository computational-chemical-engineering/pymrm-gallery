# F2.2: Krishna et al. (1997), the two-class holdup split in slurry bubble columns

From Krishna, R., de Swart, J. W. A., Ellenberger, J., Martina, G. B. & Maretto, C.,
*Gas holdup in slurry bubble columns: effect of column diameter and slurry
concentrations*, *AIChE Journal* **43**(2) 311-316 (1997),
[doi:10.1002/aic.690430204](https://doi.org/10.1002/aic.690430204).

- **Structures:** `S7` (multiphase coupling)
- **Runtime:** a few seconds.

Krishna, de Swart, Ellenberger, Martina and Maretto (1997) split the gas holdup of air in
paraffin oil with porous silica into small bubbles, whose share of the slurry they found
practically independent of the column diameter, and large bubbles, whose holdup they found
virtually independent of the slurry concentration. **On the paper's own figures each half
holds only roughly: at both solids fractions run in the `0.10 m` and in the `0.38 m` column the
small-bubble share is higher in the `0.10 m` one, and the large-bubble holdup is higher in concentrated
slurry, 1.12 <!-- claim: alpha2_ratio --> times in the paper's own correlation at the same gas flow through the large bubbles.** For a
reactor this page combines the paper's correlations with a first-order reaction per volume of gas (rate
constant illustrative, the same in both bubble classes, small-bubble phase stirred). In the `0.38 m` column
at a gas velocity of `0.30 m/s`, a solids fraction of `0.36` instead of none halves the gas holdup, but at the
same gas-free height the rate constant needed for `90 %` conversion rises only 1.24 <!-- claim: k_ratio_T_T0_stirred --> times.

The reactor numbers are consequences of the correlations, never measurements.

## Findings

- **Dense phase.** At `eps_s = 0.16`, one of the two concentrations (0 and `0.16`) run in both the `0.10 m` and the `0.38 m` column, the lowest visible `0.10 m` centre in Fig. 7 sits 0.0146 <!-- claim: dense_016_gap_D010_minus_fig6 --> in eps_df above the `0.38 m` Fig. 6 mean, 0.0098 <!-- claim: dense_016_margin --> clear of the read error and two standard errors (`0.10 m` circles hidden in the dark `0.38 m` diamond stack could not be seen). Without solids the highest `0.10 m` circle of Fig. 7 is centred at 0.313 <!-- claim: fig7_es0_high -->, above the highest `0.38 m` marker of Fig. 6 at 0.292 <!-- claim: fig6_max_es0 -->, and eq. 1 with the totals of Fig. 4b and the eps_b of Fig. 8a gives 0.303 <!-- claim: eq1_edf_D010_low --> to 0.313 <!-- claim: eq1_edf_D010_high --> in 5 <!-- claim: eq1_n_D010 --> runs of the `0.10 m` column against the `0.38 m` mean of 0.256 <!-- claim: fig6_mean_es0 -->. The voidage does not fall steadily with diameter: the bottom of the same stack is open `0.19 m` squares, the lowest centred at 0.228 <!-- claim: fig7_es0_low -->, below the lowest `0.38 m` marker of Fig. 6 (0.240 <!-- claim: fig6_min_es0 -->). At `eps_s` `0.25` and `0.35` the `0.10 m` stacks contain the interpolated `0.38 m` means (0.065 <!-- claim: dense_D038_interp_es025 --> and 0.017 <!-- claim: dense_D038_interp_es035 -->), as the paper's "virtually independent of the column diameter" says. Table 1 lists one column of each diameter, so the figures do not show what causes the difference. The `0.38 m` Fig. 6 means sit below eq. 4 in 4 <!-- claim: fig6_series_below_eq4 --> of 4 series.
- **Dilute phase.** Relative to the `0.10 m` markers (`eps_s` 0, `0.05` and `0.10` pooled, 2 <!-- claim: fig8_n_D010_es0 -->, 7 <!-- claim: fig8_n_D010_es005 --> and 8 <!-- claim: fig8_n_D010_es010 --> markers), the large-bubble amplitude is 1.104 <!-- claim: dilute_ratio_D019_low --> at `0.19 m` and 0.880 <!-- claim: dilute_ratio_D038_low --> at `0.38 m`, where `N = 0.18` predicts 0.891 <!-- claim: N018_factor_D019 --> and 0.786 <!-- claim: N018_factor_D038 -->; with only the eps_s 0 circles as reference the ratios are 1.108 <!-- claim: dilute_ratio_D019_es0ref --> and 0.884 <!-- claim: dilute_ratio_D038_es0ref -->, so the direction does not depend on the choice of reference series. Judged by the marker scatter no single power of `D_T` fits the three columns (chi-square 59 <!-- claim: dilute_free_N_chi2 --> on one degree of freedom; the formal weighted fit N = 0.11 <!-- claim: dilute_free_N --> is not a fit); with the scatter between the three `0.10 m` series as the unit chi-square is 5.0 <!-- claim: dilute_free_N_chi2_series -->, and that scatter rests on three series, so a single power is not excluded. Pair by pair the exponent is -0.154 <!-- claim: dilute_pair_N_010_019 -->, 0.096 <!-- claim: dilute_pair_N_010_038 --> and 0.327 <!-- claim: dilute_pair_N_019_038 -->, and on the abscissa range the three series share the formal fit gives 0.30 <!-- claim: dilute_free_N_shared_range -->, so a single N depends on the range chosen. The standard errors are of the marker scatter: the `eps_s` `0.05` and `0.10` series of the `0.10 m` reference differ by 11.9 % <!-- claim: dilute_D010_subseries_gap --> (4.7 <!-- claim: dilute_D010_subseries_z --> marker standard errors). With the series as the unit of scatter the `0.19 m` ratio is 1.4 <!-- claim: dilute_series_z_vs_1_D019_low --> from 1 and 3.0 <!-- claim: dilute_series_z_vs_N018_D019_low --> from 0.891 <!-- claim: N018_factor_D019 --> series-level standard errors, the `0.38 m` ratio -1.8 <!-- claim: dilute_series_z_vs_1_D038_low --> from 1. The total holdup without solids falls with diameter (0.43 <!-- claim: total_es0_U033_D010 -->, 0.40 <!-- claim: total_es0_U033_D019 --> and 0.37 <!-- claim: total_es0_U033_D038 --> at `0.33 m/s`); eq. 1 turns a higher eps_df into a lower eps_b, so the two halves are not independent tests. At `0.38 m` the high-slurry amplitude is 1.148 <!-- claim: slurry_ratio_D038 --> times the low-slurry one: against 1 that is +5.8 <!-- claim: slurry_ratio_z_vs_1_D038 --> marker-level and 1.8 <!-- claim: slurry_series_z_vs_1_D038 --> series-level standard errors; against the paper's own alpha2 step of 1.119 <!-- claim: alpha2_ratio --> it is +1.1 <!-- claim: slurry_ratio_z_vs_alpha2_D038 --> marker-level and 0.3 <!-- claim: slurry_series_z_vs_alpha2_D038 --> series-level. "Virtually independent of slurry concentration" is the paper's wording while its own correlation carries that step. The isolated Fig. 8b markers sit 4.3 % <!-- claim: slurry_selected_over_band_D038 --> higher than all 101 <!-- claim: fig8_n_band_b --> Fig. 8b markers, the size of the selection effect.
- **Printed constants.** The Fig. 5 lines for `eps_s` 0 and `0.05` are -16.6 % <!-- claim: fig5_gap_eq2_es0 --> and 17.5 % <!-- claim: fig5_gap_eq2_es005 --> off eq. 2; the Fig. 7, 8 and 9 lines are eqs. 4, 6 and 7 as printed.
- **Reactor consequence.** At `D_T = 0.38 m` and `U = 0.30 m/s`, going from no solids to `eps_s = 0.36` halves the holdup and, for a first-order rate per volume of gas with the same constant in both classes, cuts the low-conversion capacity 2.61 <!-- claim: capacity_ratio_k0 -->-fold but raises the k H0/U needed for `X = 0.9` (dense phase stirred) only 1.236 <!-- claim: k_ratio_T_T0_stirred -->-fold (rate constant illustrative).

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the correlations (eqs. 1 to 7), the closed-form two-class reactor (`split`, `conversion`, `d_required`, `crossing`) and `TwoClassReactor` (the reactor on pymrm operators, one `newton` step) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/krishna-1997-printed-numbers.csv` | the printed constants and Table 1, as strings |
| `data/krishna-1997-fig*.csv` | pixel reads of Figs. 4 to 9 with their values, each with a provenance sidecar holding the tick calibration and read error |
| `data/check_values.csv` | independent check values of the page's functions |

## Corrections

- 2026-12-23: called `eps_s = 0.16` "the only concentration run in both columns" (`0.10 m` and `0.38 m`). Table 1 lists two: `eps_s` 0 and `0.16`.
- 2026-12-23: said that at `eps_s = 0` the diameters "cannot be separated", so that the figures compare them at one concentration. The top of that stack in Fig. 7 is open `0.10 m` circles, and eq. 1 with Figs. 4b and 8a gives the `0.10 m` eps_df there; it lies above the `0.38 m` values, as at `0.16`.
- 2026-12-23: gave the lowest visible `0.10 m` centre of Fig. 7 at `eps_s = 0.16` as 0.0198 above the `0.38 m` mean (0.0149 clear of the errors). The gap between two circles had been taken for the lowest circle; the values are 0.0146 <!-- claim: dense_016_gap_D010_minus_fig6 --> and 0.0098 <!-- claim: dense_016_margin -->.
- 2026-12-23: said that 5 of the 9 single-diameter groups of Fig. 7 have eq. 4 inside their range. The upper circle of the `0.10 m`, `eps_s = 0.35` group had been missed; it is 6 <!-- claim: fig7_groups_eq4_inside -->.
- 2026-12-23: labelled six markers of Fig. 8b (five pluses, one circle) that the image does not show there, and missed four that it does show (two pluses, two crosses). The slurry ratio at `0.38 m` was given as 1.152 from 17 markers; it is 1.148 <!-- claim: slurry_ratio_D038 --> from 16 <!-- claim: fig8_n_D038_high -->.
- 2026-12-23: gave the top of the Fig. 7 stack at `eps_s = 0` as 0.308. It is 0.313 <!-- claim: fig7_es0_high -->: the arc over the axis line had been cut off.
- 2026-12-23: said that no single power of `D_T` fits the three columns. That holds for the marker scatter only; with the scatter between series a single power is not excluded.
- 2026-12-23: said that the mixing of the dense phase hardly matters. That holds at `0.30 m/s` for `eps_s` 0 and `0.36`; at `0.10 m/s` and `0.16` it changes the required k H0/U by 24 %.
- 2026-12-23: advised to change `T` for another column. That stops with a `KeyError` for any column outside Table 1; the way that works is a direct call of `split` with your own H0.
- 2026-12-23: advised that new figure data need only a CSV for the `study_*` functions. Those functions are written for this paper's figures and series; compare other data with the functions of `model.py`.
