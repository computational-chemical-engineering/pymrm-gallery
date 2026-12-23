# A4.7: Maxwell–Stefan diffusion in zeolite micropores: which diffusivity is constant under weak and under strong confinement

A Fick diffusivity measured in a zeolite is a Maxwell–Stefan (M–S) diffusivity times
a thermodynamic factor Γ read off the adsorption isotherm. **Krishna & Baur's review
(2003) gives two scenarios, and with a Langmuir isotherm they are opposite: under
weak confinement (methane in the zeolite MFI) the M–S diffusivity is constant and
the Fick one rises, by a factor of 10 <!-- claim: swing_weak_advantage --> up to 90
% occupancy; under strong confinement (CF₄) the Fick one is constant and the M–S one
falls by the same factor.** The scenarios are idealised: the review adds that
interactions between the adsorbed molecules matter too, and the simulated CF₄ it
cites rises above the constant beyond about 6 molecules per unit cell, of a
saturation of 15. With an inflected isotherm neither needs to be constant: if the
strong scenario is assumed for 3-methylpentane, the Fick diffusivity changes by a
factor of 11.4 <!-- claim: mp3_fick_swing_strong --> and the M–S one by 8.8
<!-- claim: mp3_ms_swing_strong_range --> over the loadings of the review's
desorption example. These factors are computed from the review's equations, and no
measurement is used.

Reproduces the single-component core of Krishna, R. & Baur, R. (2003),
*Modelling issues in zeolite based separation processes*, Separation and
Purification Technology **33**(3) 213–254
([doi:10.1016/S1383-5866(03)00008-X](https://doi.org/10.1016/S1383-5866(03)00008-X)):
the Maxwell–Stefan flux law for a sorbate against a stationary framework, the
thermodynamic correction factor `D = eth * Gamma`, the two loading scenarios the
review distinguishes, and the transient uptake problem it solves in a spherical
crystallite.

## Files

- `index.py` / `index.ipynb`: the page (paired by jupytext).
- `model.py`: `Isotherm` (the dual-site Langmuir of eq. 32, its exact inverse,
  eq. 33 and the roots that locate its extrema), `karger` (eqs. 23 and 24), the
  series eq. (30) with its tail bound, eq. (31), and `Crystal`, the spherical
  crystallite with a loading-dependent diffusivity solved with pymrm.
- `test_model.py`: the Sherwood number at three-quarters uptake against the stored value, the
  isotherm inverse and the single-site collapse, a constant-D crystal against
  eq. (30), and one loading-dependent Newton run.
- `data/krishna-baur-2003-sorption-parameters.csv`: the review's printed
  *inputs*: the DSL isotherm parameters of Tables 1 and 2, the benzene
  parameters printed inside the caption of Fig. 9, the jump frequencies and MFI
  cell dimensions behind eq. (23), and the two diffusivities of Section 4.1.
- `data/krishna-baur-2003-printed-results.csv`: the review's printed
  *outputs*, the targets the page is scored against, including **both** of the
  two values it prints for one orientation-averaged diffusivity, each with the
  string as printed.

## The result

**Tier 6: reproduction, not validation.** Every target on this page is a number
Krishna & Baur themselves computed; none is a measurement. The review's
experimental comparisons for a single component are in figures (Garg & Ruthven's
ethane uptake, Shah's benzene diffusivities, Millot's Arrhenius data), with one
exception found in the text: a pure-component nC₆/3MP permeation selectivity of 1.3
(Funke et al.), which page `H1.9` compares with the same flux law. Nothing here
rests on a measurement.

The printed targets reproduce to 0.78 % <!-- claim: targets_worst_rel_dev --> at
worst (the review's LDF constant "corresponding to a 75% approach to
equilibrium", against a computed 75.59 % <!-- claim: F_at_Sh10 -->). The DSL isotherm gives the review's two worked
3MP loadings within half a unit of their printed last digit (at worst
0.41 <!-- claim: dsl_3MP_halfunits_max --> of it); the permeation flux ratio lies
-0.17 % <!-- claim: flux_ratio_rel_dev --> from the printed fluxes' ratio, and
dropping the thermodynamic factor moves it by a factor of
3.73 <!-- claim: flux_ratio_gamma_lever -->. Three further printed numbers do not
follow from eq. (23) and are reported as inconsistent, not scored as agreement: D_z
of 2MH (a factor of two), the running text's average built on it
(4.2 % <!-- claim: karger_eq23_vs_text_rel -->) and the CH₄ average
(5.0 % <!-- claim: karger_CH4_unhalved_rel_dev -->; it agrees to
-0.25 % <!-- claim: karger_CH4_halved_rel_dev --> only with D_z halved).

**A factor of two in eq. (23).** The review prints two values of one
orientation-averaged zero-loading diffusivity, 4.1 % <!-- claim: karger_table3_vs_text_rel -->
apart. Recomputing Kärger's eq. (23), x and y reproduce to
0.29 % <!-- claim: karger_xy_max_rel_dev -->, and the printed D_z is
0.50005 <!-- claim: karger_z_printed_over_computed --> of the computed one: half the
computed value lies within half a unit of the printed last digit. Table 3 is
the value consistent with eq. (23) once the misprinted denominator is repaired
(0.070 % <!-- claim: karger_table3_rel_dev -->; with the denominator as printed the
average is 7.3 % <!-- claim: karger_as_printed_table3_dev --> too high), the running
text the one consistent with its own printed D_z
(-0.013 % <!-- claim: karger_text_rel_dev -->).
The review applies eq. (23) a second time, to CH4, and prints only the average:
the halved relation reproduces it to -0.25 % <!-- claim: karger_CH4_halved_rel_dev -->
and the repaired relation without the halving misses by
+5.0 % <!-- claim: karger_CH4_unhalved_rel_dev -->.
So both worked examples in the running text use a halved D_z, and Table 3 does not.
Table 3 is right: the halved value breaks the resistance identity
c²/D_z = a²/D_x + b²/D_y, which follows from the channel geometry. For 2MH use the
average of Table 3, not that of the running text, although the review says that
these values, the halved D_z included, agree with KMC simulations; that comparison could
not be checked here. Whether Kärger's paper (1991, not read) prints
the factor is not known here.

**The question of the page.** Is the M–S diffusivity the less loading-dependent
one? With a Langmuir isotherm and occupancies up to 0.9: yes by a factor of
10 <!-- claim: swing_weak_advantage --> in the review's weak-confinement scenario
(eth constant, D rises as Γ), and no by the same factor in its strong-confinement
scenario (eth = eth(0)(1−θ) cancels Γ, D constant). The factor is algebra
(Γ = 1/(1−θ)) and its size is set by the loading range; the direction is the
finding. The review states both scenarios itself, and reports that simulated CF₄
rises above the constant of eq. (20) beyond about 6 molecules per unit cell, of a
saturation of 15.

**The uptake problem.** With the non-linear eq. (18) the time-averaged
Sherwood number at three-quarters uptake runs from 12.82 <!-- claim: sh75_weak_03_ext --> at
θ_s = 0.3 to 35.98 <!-- claim: sh75_weak_09_ext --> at θ_s = 0.9, extrapolated in step and cell
size, against the series' 10.078 <!-- claim: sh75_series_exact -->; the production curves read
them low by at most 0.5 <!-- claim: sh75_production_rel_err --> %.
In the review's 3MP example desorption is slower than adsorption under both loading
scenarios (smallest gap in F 0.114 <!-- claim: mp3_asymmetry_gap_min -->). Its
statement that adsorption is nearly at equilibrium at Fo = 0.04 fits constant eth
(F = 0.985 <!-- claim: mp3_F_ads_eq17 -->) and not eq. (19)
(F = 0.785 <!-- claim: mp3_F_ads_eq19 -->).

**The linear driving force** with Sh = 10 is up to
0.17 <!-- claim: ldf_const_shortfall --> low in F at constant D, early in the uptake,
and within 0.036 <!-- claim: ldf_const_late_dev --> from F = 0.7 on. Under weak
confinement with a Langmuir isotherm, with D = eth(0), it falls behind by up to
0.21 <!-- claim: ldf_weak_shortfall_03 --> at θ_s = 0.3 and
0.43 <!-- claim: ldf_weak_shortfall_09 --> at θ_s = 0.9.

## Validation

- Eq. (33) against a central difference of ln P in ln Θ: worst gap
  2.5e-6 <!-- claim: gamma_eq33_vs_numerical -->, inside the difference's own
  truncation and round-off budget; it fails when a site factor is dropped.
- The crystal against the exact series eq. (30), cell size and step refined on
  separate ladders: observed order 0.99 <!-- claim: dt_observed_order --> in the
  step and 1.95 <!-- claim: space_observed_order --> in cell size; the spatial error
  of the finest grid is about 1e-5 relative, a figure that
  depends on the order used to extrapolate; the
  production curves carry 1.54e-3 <!-- claim: production_rel_err --> of
  time-integration error, the resolution limit used for eq. (31).
- The same ladders on the 3MP desorption: the production value is
  1.6e-3 <!-- claim: nl_production_err --> from the value extrapolated in both,
  against the asymmetry gap above.
- Every solve is checked: `newton` reports success on every implicit step.
- A defect-injection table: every claim that is not a named identity fails at
  least one row (cell dimensions, the printed eq. 23c, transposed printed digits,
  isotherm rows, factors of eq. 33, the difference step, the loading range, the
  loading dependence of D, the geometry index, the crystal resolution, the
  step schedule, the ladders, the prefactor and length of the series, the
  membrane stoichiometry).

## What pymrm adds

pymrm supplies the crystallite: `construct_grad` and `construct_div` for the
sphere, `construct_boundary_value_matrices` for the boundary-face loadings,
`newton` per backward-Euler step for the loading-dependent diffusivity, and from
`pymrm.checks` `find_roots` (extrema of Γ, roots of eqs. 30 and 31, crossings on
the solved model) and `observed_orders` (the refinement ladders). The algebra of
eqs. (23), (32) and (33) and the two-extrema survey are the page's own.

**One headline has no printed target behind it.** The "two extrema in Γ" survey
rests on hand-transcribed Table 1 rows; only C1 and nC4 are certified by
anything, and the eq. (33) identity check is blind to a wrong parameter. The
page measures the exposure instead: of the injected single-character slips,
1 <!-- claim: extrema_survey_verdicts_moved --> rewrites the survey's count, and
another moves the 2MB minimum from 5.71 <!-- claim: extrema_2MB_thmin --> to
4.19 <!-- claim: extrema_2MB_thmin_slipped --> with every verdict unchanged.

**What the page does not reproduce.** The review's Fig. 10(a) reports an
inflection in the 3MP desorption kinetics; under neither stated loading
dependence does the desorption rate rise at any step
(0 <!-- claim: mp3_desorption_rate_rises --> steps). On a logarithmic time axis every
curve has an inflection, one at constant D too, and the axis of the figure is not
known here. The claim lives in an undigitised figure and the page does not resolve
it.

**Three printed defects are recorded, none silently fixed:** the sign of
eq. (25); `nu_zz + nu_zz` in the denominator of eq. (23c); and the symbol
`nu_str` printed twice in the sentence supplying the CH4 jump frequencies, where
the second must be `nu_zz`. The third is a repair by inference and is flagged as
one in the CSV row's note, in both sidecars and on the page.

## Scope

Single component only. Mixture diffusion, the exchange coefficients, IAST and
the membrane selectivities are case `H1.9`; the argument for cutting there rather
than at micropore/membrane is on the page.

**Source text.** The Elsevier full-text API, PII `S138358660300008X`, with the
authorised institutional key. `docs/pdf-findings.md` lists this article as
born-digital and usable for numbers; signs and subscripts were not compared with a
page image, so what is called printed here is what that text has. No PDF or page
image is stored.

## Corrections

- 2026-12-23: said adsorption of 3MP is nearly complete at Fo = 0.04 under both loading scenarios. It is under eq. (17) (F = 0.985 <!-- claim: mp3_F_ads_eq17 -->) and not under eq. (19) (F = 0.785 <!-- claim: mp3_F_ads_eq19 -->).
- 2026-12-23: said the correction factor "removes a divergence, not a dependence" and that the pole in D lives in Γ in both scenarios. With a Langmuir isotherm the factor carries the whole dependence in the weak scenario; in the strong one D is constant and has no pole.
- 2026-12-23: advised that a strongly confined system has a constant Fick diffusivity and that the loading dependence of the measured D tells the scenarios apart. Both hold for a single-site Langmuir isotherm only; for 3MP under eq. (19) D varies by a factor of 11.4 <!-- claim: mp3_fick_swing_strong -->.
- 2026-12-23: dated Kärger's relations 1973. The review's reference [24] is J. Phys. Chem. 95 (1991) 5558-5560.
- 2026-12-23: said Table 3 agrees with eq. (23) "as printed" (0.070 % <!-- claim: karger_table3_rel_dev -->) and that the relation as printed misses the CH₄ average by +5.0 % <!-- claim: karger_CH4_unhalved_rel_dev -->. Both numbers belong to eq. (23) with its misprinted denominator repaired; as printed it is 7.3 % <!-- claim: karger_as_printed_table3_dev --> from Table 3.
- 2026-12-23: called the catalyst pellet of `B1.1` the steady version of the crystallite. The crystallite has no reaction, and its steady state is the uniform surface loading.
- 2026-12-23: called Table 3's average the odd one out and left open which D_z is right. Table 3 is right; the halved D_z breaks c²/D_z = a²/D_x + b²/D_y.
- 2026-12-23: said that every single-component measurement in the review is in a figure. The text prints one: a pure-component nC₆/3MP permeation selectivity of `1.3` (Funke et al.).

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```
