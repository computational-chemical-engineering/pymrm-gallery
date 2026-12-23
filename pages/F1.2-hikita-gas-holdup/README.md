# F1.2: Hikita et al., gas holdup with liquid and gas properties

Hikita, Asai, Tanigawa, Segawa and Kitao, "Gas hold-up in
bubble columns", *Chem. Eng. J.* **20** 59-67 (1980),
[doi:10.1016/0300-9467(80)85006-4](https://doi.org/10.1016/0300-9467(80)85006-4).

**The gas-holdup correlation of Hikita and co-workers (1980, eq. 8) carries the gas
density and viscosity; that of Akita and Yoshida (1973) does not. Between 4.2 and 38.0 cm/s,
the gas velocities of the paper, the two agree within 10 %, the maximum deviation printed for
eq. 8 from its own data, over on average about half of the range, and differ by more somewhere
for each of the 12 <!-- claim: n_fitted_maxdev_gt_10 --> fitted systems; for three of them the excess is within the rounding of a
printed exponent.** The paper's points for hydrogen and a hydrogen-rich mixture in water, and
for air in aniline, lie closer to eq. 8, but eq. 8 was fitted to them and they come from one
narrow column with one nozzle, so this is no independent test. For aqueous methanol, not used
in the fit, the paper reports holdups up to 50 % above eq. 8, although such a solution can lie
inside its printed range. This is a correlation page: it calls no pymrm operator.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/hikita-1980-printed-numbers.csv` | every constant, window bound, range and printed deviation the page uses, as printed |
| `data/hikita-1980-table2-properties.csv` | Table 2, the properties of the systems, as printed (CGS) |
| `data/hikita-1980-fig2.csv` | holdup against gas velocity for four gases in water, digitised from Figure 2 |
| `data/hikita-1980-fig3.csv` | observed against calculated holdup of the fitted systems, digitised from Figure 3 |
| `data/digitise.py` | the readings of both figures and their calibration; writes the two figure CSVs |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. Akita and Yoshida's
constants and water at 20 C are loaded from
[F1.1](../F1.1-akita-yoshida-bubble-column/), and one check value from
[F1.8](../F1.8-shah-bubble-column-kla/).

## Things to know before reusing this

- Eq. 8 and Akita-Yoshida differ by more than the maximum deviation printed for eq. 8
  somewhere in the paper's velocity range for all 12 <!-- claim: n_fitted_maxdev_gt_10 --> of the
  12 <!-- claim: n_fitted --> fitted systems (9 <!-- claim: n_fitted_maxdev_gt_10_beyond_rounding --> by more
  than the rounding of the printed $Mo$ exponent moves the ratio); air-water clears
  `10 %` by only 0.0032 <!-- claim: maxdev_air_water_excess -->. The ratio of Akita-Yoshida to eq. 8 is a
  shape factor, the same function of the Akita-Yoshida holdup for every system, peaking at
  1.0545 <!-- claim: shape_factor -->, times a property factor: 1.2671 <!-- claim: P_H2_water --> for H2 in
  water, 0.8285 <!-- claim: P_air_nbutanol --> for n-butanol. Neither formula has a
  column diameter.
- The printed window (bounds taken to half a unit of their last digit) excludes
  air-methanol, a fitted system: its gas-to-liquid viscosity ratio is 1.511 <!-- claim: mr_methanol_over_bound -->
  times the upper bound. H2-water is inside only through that half unit: its
  $\rho_G/\rho_L$ is -0.2645 <!-- claim: halfunits_rr_lo --> half-units from the printed lower bound
  `8.4e-5` (positive is inside). The window excludes water systems below a gas velocity of
  0.0793 <!-- claim: u_enter_Ca_window_air_water --> m/s (air-water, strict bound), although the experiments start
  lower. The printed window leaves out part of the fitted data: 1 <!-- claim: f3_n_below_Ca --> of
  the 33 <!-- claim: f3_n_assigned --> assigned Figure 3 markers is below the lower $Ca$ bound, and
  air-methanol is above the upper $\mu_G/\mu_L$ bound.
- The window is no guarantee: `window_u` accepts 53 wt % methanol at every velocity of the paper, while the
  paper reports holdups up to 50 % above eq. 8 for aqueous methanol (p. 64).
- `ionic_strength` and `f10` work in mol/L; the holdup functions take SI arguments.
- In Figure 2, at matched velocity, H2 lies -0.158 <!-- claim: f2_H2_air --> ±
  0.011 <!-- claim: f2_H2_air_se --> in ln(holdup) from air, where Akita-Yoshida (no gas
  effect) gives 0. Eq. 8 puts H2 at 0.7892 <!-- claim: gasfactor_H2_water --> of air, so the markers show
  a smaller drop: a misfit of 8.222 % <!-- claim: f2_H2_air_misfit --> in holdup; the ± is about one reading error of a marker, the misfit several. H2 and the 5:1 mixture miss eq. 8's gas factor
  (t = +7.3 <!-- claim: f2_H2_air_t8 --> and -3.8 <!-- claim: f2_51_air_t8 -->); the 1:1 mixture follows it
  (t = -0.4 <!-- claim: f2_11_air_t8 -->). The miss is in the ratio between gases.
- In Figure 3, eq. 8 is closer than Akita-Yoshida for H2 by 0.1592 <!-- claim: f3_pair_H2_water_in_range --> ±
  0.0181 <!-- claim: f3_pair_se_H2_water_in_range --> in absolute log ratio, on the 4 <!-- claim: f3_n_H2_water_in_range --> markers inside the velocity range.
  The ± is scatter only; a 10 px shift of each marker moves the mean by at most 0.03834 <!-- claim: f3_pair_H2_water_in_range_shift10px -->.
  Another 2 <!-- claim: f3_n_above_umax --> open squares, the H2 key, plot where eq. 8 needs a velocity beyond the
  38.0 cm/s of the experiments. The same data in five other figures (5 to 8 and 10) show H2 only up to a holdup of 0.22,
  so these two are probably drawn with the wrong key; they stay in the CSV, flagged in its sidecar, and with them the
  value is 0.1315 <!-- claim: f3_pair_H2_water --> ± 0.0231 <!-- claim: f3_pair_se_H2_water -->.
  Both figures are fitting data of eq. 8: this is how eq. 8 represents its own data, not
  validation.
- Figures 4 (held-out alcohols), 6 (the same data against Akita-Yoshida), 12 and 13 (electrolytes) are not
  digitised. The n-butanol markers of Figure 3 were not assigned (one filled down triangle stands free at about (0.28, 0.30), above
  the line, and was overlooked in the reading), so the page puts no number on the smallest property
  factor; Figure 6 shows the n-butanol data above the Akita-Yoshida line, the side on which eq. 8 puts them.
- The data are from one 10 cm column with one nozzle. The paper reports no appreciable diameter effect for air-water
  between 10 and 550 cm (Fig. 1) and somewhat lower holdups than with multi-nozzle or porous-plate spargers at lower
  velocities (p. 65); the page checks neither.

## Corrections

- 2026-12-23: said that the printed window of eq. 8 is "narrower than the plotted fitting data at both ends", counting 2 H2 markers beyond the highest velocity of the experiments. The upper bound of $Ca$ lies at 6.4 m/s for water, so the window does not cut those markers off. It leaves out one CH4-water marker below the lower $Ca$ bound and air-methanol, above the upper $\mu_G/\mu_L$ bound.
- 2026-12-23: the metadata called the H2 misfit in Figure 2 "about one reading error". It is several, about five.
- 2026-12-23: passed the held-out aqueous alcohols as inside the window and offered `window_u` for the choice, without saying that the paper reports holdups up to 50 % above eq. 8 for aqueous methanol (p. 64).
- 2026-12-23: said that `f10` takes SI arguments. It takes the ionic strength in mol/L; with mol/m3 it gives a wrong factor without an error.
- 2026-12-23: called the ratio's shape factor a "velocity-shape factor common to all systems". It is one function of the Akita-Yoshida holdup, so at one velocity it differs between liquids.
- 2026-12-23: gave the H2 result of Figure 3 first as 0.1315 <!-- claim: f3_pair_H2_water --> ± 0.0231 <!-- claim: f3_pair_se_H2_water --> on 6 markers. Two of them are probably not H2; on the other four it is 0.1592 <!-- claim: f3_pair_H2_water_in_range --> ± 0.0181 <!-- claim: f3_pair_se_H2_water_in_range -->.
