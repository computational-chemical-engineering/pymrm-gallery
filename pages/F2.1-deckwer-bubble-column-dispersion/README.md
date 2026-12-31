# F2.1: Axial dispersion and kLa in tall bubble columns

From Deckwer, W.-D., Burckhart, R. and Zoll, G., *Mixing and mass transfer in tall
bubble columns*, *Chemical Engineering Science* **29** 2177-2188 (1974),
[doi:10.1016/0009-2509(74)80025-4](https://doi.org/10.1016/0009-2509(74)80025-4).

**Deckwer, Burckhart and Zoll (1974) fitted the volumetric mass-transfer coefficient $k_La$ to
oxygen profiles in two tall bubble columns. At their tap-water run in the 15 cm column (gas 0.53 cm/s,
liquid 2.5 m3/h), such a fit to 20 evenly spaced points returns 0.831 <!-- claim: s3_fit_cy_F10BCII --> of the $k_La$ put into a
coupled liquid and gas model when the gas composition is taken as constant, and 0.943 <!-- claim: s3_fit_e7_F10BCII --> when it is
linear in height.** At the same gas velocity the constant form is about as low at all liquid flows computed from 0.4 m3/h (16.9 % <!-- claim: s3_BCII_cy_bias_VL0p4 --> low)
to 6 m3/h (15.2 % <!-- claim: s3_BCII_cy_bias_VL6 --> low); at three water runs in the 20 cm column the constant form gives 0.931 <!-- claim: s3_fit_cy_F10BCI3p0 --> to 0.987 <!-- claim: s3_fit_cy_F9BCI --> of the $k_La$ put in, within the
scatter of the paper's $k_La$ correlation for that column. The paper itself concludes that at high liquid and low gas flow neglecting the
variation of the gas composition "is not justified", changes to the linear form and reports that this raises $k_La$ by up to 20 per cent; this
page adds the error that each form leaves against the coupled model, which the paper does not solve.
All profiles are computed at the paper's
operating points with its correlations; its measured profiles are not refitted.

- **Structures:** `S7` (gas-liquid coupling), `S4` (1-D convection, dispersion and exchange)
- **Runtime:** see `meta.yaml`.

## Findings

- **S1, the dispersion coefficient: with D wrong by a factor 2 at every point, St stays within 3 per
  cent in 17 <!-- claim: s1_D1_count_within_3pct --> of 20 <!-- claim: s1_D1_case_total --> cases.**
  This is a harder test than the paper's statement, which is about its own runs, where fitted and
  measured D "may differ up to 100 per cent" while the Stanton numbers "do not differ more than 3
  per cent". With St refitted on the ports of Fig. 10, three cases lie outside: the Fig. 9 BC I
  water point with D doubled, 15.3 % <!-- claim: s1_D1_dev_out1 -->, and the Fig. 9 BC I Na2SO4
  point with D doubled, 12.7 % <!-- claim: s1_D1_dev_out2 -->, whose liquid is close to saturation
  over most of the column, and the Fig. 10 BC I point at the lower liquid flow with D halved,
  5.3 % <!-- claim: s1_D1_dev_out3 -->. On an evenly spaced design the largest change is
  24.2 % <!-- claim: s1_D2_worst_dev -->: S1 depends on where the ports are.
- **S2, plug flow: the paper's "does not exceed more than 20 per cent" holds for Fig. 11 as drawn;
  at a low liquid flow dispersion alone exceeds it.** Fig. 11's NTU line lies at
  0.840 <!-- claim: s2_fig11_ratio_min --> to 0.878 <!-- claim: s2_fig11_ratio_max --> of the BC II
  line. For a gas that stays free of oxygen (c* = 0), which isolates dispersion, the NTU St is
  0.812 <!-- claim: s2_ntu_ratio_VL2p5_min --> to 0.908 <!-- claim: s2_ntu_ratio_VL2p5_max --> times
  the dispersion St at 2.5 m3/h and 0.464 <!-- claim: s2_ntu_ratio_VL0p8_min --> to
  0.622 <!-- claim: s2_ntu_ratio_VL0p8_max --> at 0.8 m3/h. In a real run the gas takes up oxygen. The
  formula ln(c0/c(1)), which takes c* = 0, then gives 0.70 <!-- claim: s2_ntu_ratio_coupled_H2O -->
  of the St of the water run of Fig. 10 (outlet of the coupled model), against
  0.918 <!-- claim: s2_ntu_ratio_printed_H2O --> from dispersion alone: the larger part of that error
  is the neglected oxygen in the gas, not plug flow. The paper does not print which equilibrium
  concentration its NTU evaluation used.
- **S3, the gas composition: the paper concludes that at high liquid and low gas flow "the neglect of
  the variation of the gas composition is not justified"; the coupled model adds the error that each
  form leaves.** The mole
  fraction changes by 0.0150 <!-- claim: s3_dyt_F10BCII --> at the most affected of the four points,
  inside the paper's "value of 0.04", and eq. 7 raises St over constant y by at most
  13.4 % <!-- claim: s3_eq7_gain_max -->, inside "up to 20 per cent". At the lowest gas and highest
  liquid flow of the paper's ranges (BC II water, 0.25 cm/s, 6 m3/h) the change is
  0.029 <!-- claim: s3_dyt_corner --> and the gain 16.0 % <!-- claim: s3_eq7_gain_corner -->.
  Against the coupled model, fitted on evenly spaced points (`x = k/20`), constant y gives 0.831 <!-- claim: s3_fit_cy_F10BCII --> of the true St
  at the BC II water point of Fig. 10, beyond the 14.6 % <!-- claim: t1_scatter_BCII_water -->
  scatter; eq. 7, used for Fig. 10, gives 0.943 <!-- claim: s3_fit_e7_F10BCII -->, within it. At
  the three BC I water points constant y gives 0.931 <!-- claim: s3_fit_cy_F10BCI3p0 --> to
  0.987 <!-- claim: s3_fit_cy_F9BCI -->, within the scatter. In the 15 cm column (BC II),
  at the gas velocity of that Fig. 10 point (0.53 cm/s) and with `x = k/20`,
  the constant-y bias is beyond the 14.6 % <!-- claim: t1_scatter_BCII_water --> scatter at all 13 <!-- claim: s3_BCII_scan_cy_beyond_scatter -->
  scanned liquid flows of 0.4 to 6 m3/h, and at
  12 <!-- claim: s3_BCII_scan_cy_beyond_scatter_csat0p95 --> of them with c*_sat 5 % lower. With
  n_G0 at the top pressure instead of the entry pressure eq. 7's gain is
  18.3 % <!-- claim: s3_sens_ptop_gain_max -->, 21.9 % <!-- claim: s3_eq7_gain_corner_ptop --> at the
  extreme flows, just above "up to 20 per cent".

Table 1 is a regression of fitted values, and its BC II water row includes Chang's data from another
column (p. 2185). Its scatter is a mean deviation of single runs; a smaller bias still moves the
fitted values in one direction.

## Assumptions

- D is taken from eq. 1. With the line of Fig. 5 for BC I instead, St of S1 stays within 3 per cent
  in 16 <!-- claim: s1_D1_count_within_3pct_Dfig5 --> cases and its largest change is
  17.8 % <!-- claim: s1_D1_worst_dev_Dfig5 -->.
- The feed of every BC I absorption point is an assumed value, 0.6 mg/l: the open-circle marks on
  the ordinates of Figs. 9 and 10 cannot be assigned to one curve by marker shape. Over their range
  the count of S1 is 16 <!-- claim: s1_D1_count_within_3pct_feed0p2 --> (0.2 mg/l) or
  17 <!-- claim: s1_D1_count_within_3pct_feed1p4 --> (1.4 mg/l) and the largest change
  14.7 % <!-- claim: s1_D1_worst_dev_feed0p2 --> to 16.7 % <!-- claim: s1_D1_worst_dev_feed1p4 -->.
- The feed of the BC II water desorption point is the square mark on Fig. 10's ordinate.
- H is not printed: it is set from Benson and Krause's (1984) oxygen saturation of water.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the closed forms A6 to A20 (`adm_profile`, misprints corrected), `fit_stanton`, `CoupledColumn` (liquid dispersion and gas plug flow, one Newton system on pymrm operators) and `coupled_bvp` (the same by `solve_bvp`) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/deckwer-1974-*.csv` | printed numbers and figure reads, each with its provenance sidecar |
| `data/check_values.csv` | values of the page's functions at one test condition from a second route |

## Corrections

- 2026-12-31: the reuse advice said to solve `CoupledColumn` (or `coupled_bvp`) where the change of the gas composition matters, beside the advice to fit with `fit_stanton`, and did not say that only `coupled_bvp` can be given to `fit_stanton`. With `CoupledColumn` the fit returns `nan`, because that class drops the imaginary part of St.
- 2026-12-31: the reuse advice said that the S1 map shows where Pe matters, for another column. The map holds for the paper's two columns; a wider column at the same flows can depend much more on the dispersion coefficient.
- 2026-12-31: the opening described the run in the 15 cm column by its low gas and high liquid flow. The error of the constant gas composition at that gas velocity is about as large at a low liquid flow.
- 2026-12-23: gave 0.918 as the ratio of an NTU evaluation to the dispersion model "for the water run of Fig. 10", and derived from Fig. 11 the liquid flows of the paper's NTU runs. The 0.918 is the effect of dispersion alone; the formula used, which takes c* = 0, gives 0.70 <!-- claim: s2_ntu_ratio_coupled_H2O --> on the outlet of the coupled model. The paper does not print the equilibrium concentration it used, so the flows cannot be inferred.
- 2026-12-23: said that the paper "defends" its evaluation with S1 to S3, and called the choices tested its "three simplifications". The paper itself concludes that the variation of the gas composition may not be neglected at high liquid and low gas flow, and plug flow and the stirred tank are the usual evaluations that it replaces.
- 2026-12-23: said that the profiles of the Fig. 9 BC I water and Na2SO4 points "are flat after the first tenth of the column". They rise to a maximum and then fall towards the top; what is small is the distance to saturation.
- 2026-12-23: the reuse advice gave `adm_profile` "the gas composition as a polynomial". It takes the coefficients of the equilibrium concentration, which includes the pressure (`cstar_coefficients`).
