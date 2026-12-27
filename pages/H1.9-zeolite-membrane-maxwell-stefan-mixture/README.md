# H1.9: Maxwell–Stefan mixture diffusion in a zeolite membrane

Mixture diffusion in an MFI (silicalite) membrane, from Krishna, R. & Baur, R.,
*Modelling issues in zeolite based separation processes*, **Separation and
Purification Technology 33**(3) 213–254 (2003),
[doi:10.1016/S1383-5866(03)00008-X](https://doi.org/10.1016/S1383-5866(03)00008-X).

A silicalite membrane is fed methane at 95 kPa and n-butane at 5 kPa, for which the
pure-component fluxes predict a butane-over-methane permeation selectivity of 1.73 <!-- claim: a47_sp_pure -->.
**In the Maxwell–Stefan model of Krishna & Baur two effects raise that selectivity:
butane displaces methane from the pores, which alone gives 12 <!-- claim: SP_955_infinite -->, and the exchange
coefficient between the two sorbates is finite, so that the slow butane holds back the
fast methane, which brings it to 488 <!-- claim: SP_955_finite -->.** Bakker measured 380 <!-- claim: measured_bakker_95_5 -->. These values hold for the
review's inputs: butane diffusing a hundred times slower than methane, an exchange
coefficient interpolated from the pure-component diffusivities, and a mixture isotherm
from ideal adsorbed solution theory (IAST). The measurements do not validate those
inputs: for an equimolar feed the model is more than three times too high, and for two
hexane isomers it matches the measured mixture but not the measured pure components.

The review was read as the text of the Elsevier full-text API only; no page image
of it is on disk, and Bakker's thesis and the paper of Funke et al. were not read. Skoulidas, Sholl & Krishna (2003) was read on page images
for eqs. (2), (8), (19), (24) and (26).

## What is here

| | |
|---|---|
| Sections of the review | 3.1–3.4 (mixture theory) and 4.2–4.3 (MFI membrane separations) |
| Equations implemented | (38)–(47) and (53)–(65) |
| Data tier | **2**: four *measured* selectivities, printed as numbers in the review's running text |
| Validation | Funke et al.'s measured mixture selectivity reproduced to 4.3 % <!-- claim: funke_mixture_rel_dev -->, nothing fitted, inside a 1.57 <!-- claim: funke_choice_spread --> band of readings the review leaves open, all swept on the page. The same model gives 7.4 <!-- claim: funke_pure_model --> for the pure-component selectivity that Funke measured as 1.3 <!-- claim: measured_funke_pure -->, so the agreement does not validate the parameters |
| Reproduction | nine printed steady-state targets, worst 0.74 % <!-- claim: worst_steady_target_rel_dev -->; the transient peak **time** is 9.8 % <!-- claim: peak_time_shortfall --> early at the production time step, 11.7 % <!-- claim: peak_time_shortfall_at_finest_dt --> at the finest step tried, and is reported as an open tension |
| Files | `index.py` (edited source, paired with `index.ipynb`), `model.py` (IAST, the friction matrix, the membrane), `test_model.py` |

The single-component half of the same review is
[`A4.7`](../A4.7-zeolite-micropore-maxwell-stefan/) and is not repeated here.
The cut between the two cases is single-component / mixture, not micropore /
membrane; the reasoning is on both pages under *Reuse*.

## Data

| file | tier | what it is |
|---|---|---|
| `bakker-funke-mfi-membrane-selectivities.csv` | **2** | Four **measured** permeation selectivities, Bakker's two for CH₄/n-C₄H₁₀ and Funke et al.'s two for n-C₆/3MP, stated as numbers in the review's running text. Both origins are recorded under `origin_not_consulted`: neither is on disk and neither was opened. |
| `krishna-baur-2003-mixture-printed-results.csv` | 6 | Every mixture result the review prints as a number. The authors' own computed output; comparing against it is reproduction. |
| `krishna-baur-2003-mixture-parameters.csv` | 6 | The parameters that appear only in the mixture sections (3.3, 3.4, 4.3). |

Tables 1 and 2, the MFI density and the Section 4.1 single-component results are
loaded from `A4.7`. Every finding `A4.7` states about the rows used is listed in
*The data*, and every borrowed row that is compared with something is printed
beside this page's own value.

## Headline results

**Against measurement** (the only validation on the page):

| | model against measured |
|---|---|
| Funke, nC₆/3MP mixture at 15 kPa | +4.3 % <!-- claim: funke_mixture_rel_dev --> |
| Funke, nC₆ and 3MP as pure components | 5.7 <!-- claim: funke_pure_model_over_measured --> times |
| Bakker, 95–5 CH₄/nC₄ | 1.28 <!-- claim: bakker_955_model_over_measured --> times |
| Bakker, 50–50 CH₄/nC₄ | 3.4 <!-- claim: bakker_5050_model_over_measured --> times |

With the exchange coefficients removed the same model is
31 <!-- claim: bakker_955_infinite_too_low --> and
11 <!-- claim: bakker_5050_infinite_too_low --> times *too low* for Bakker's two
feeds. Both measurements lie between the two models, nearer the finite-exchange
one on a log axis, so at the review's diffusivity ratio of 0.01 <!-- claim: D_ratio_nC4_C1 -->, which it states
without a source, the data favour finite exchange while agreeing quantitatively
with neither. With that ratio refitted to 0.31 <!-- claim: refit_ratio_infinite -->
the infinite-exchange model gives 380 <!-- claim: refit_SP_955_infinite --> and
167 <!-- claim: refit_SP_5050_infinite -->, closer to both measurements, and in the reciprocal
form below finite exchange with a ratio of 0.051 <!-- claim: refit_ratio_reciprocal --> gives
380 <!-- claim: refit_SP_955_reciprocal --> and 164 <!-- claim: refit_SP_5050_reciprocal -->, so the two
selectivities alone do not decide between the models. Both models miss the measured
6.3 <!-- claim: bakker_fall_measured -->-fold fall between the feeds
(2.4 <!-- claim: bakker_fall_finite -->-fold and
2.3 <!-- claim: bakker_fall_infinite -->-fold).

**Onsager reciprocity.** The review takes Ð_ij = Ð_ji. With different saturation
capacities reciprocity requires Θ_j,sat Ð_ij = Θ_i,sat Ð_ji (Skoulidas, Sholl & Krishna,
Langmuir 19 (2003) 7977, eq. (24)); the printed form is off by a factor
1.9 <!-- claim: onsager_ratio_eq43 --> for C1/nC4. Their interpolation, eq. (26), with
Ð_i in place of their self-exchange coefficients, gives
341 <!-- claim: SP_955_reciprocal --> and 151 <!-- claim: SP_5050_reciprocal -->
for Bakker's two feeds and 24.1 <!-- claim: SP_funke_reciprocal --> for Funke's
mixture. This is the effect of the capacities alone and no evidence for the corrected
form: the paper gives no self-exchange coefficient for butane or the hexanes.

**The transient peak time and the membrane thickness.** The review never prints
the thickness; `A4.7` reconstructed it from a single-component flux. The four
mixture fluxes do not test it, because it cancels out of them identically. The
transient methane peak time carries it as δ²; it lands
9.8 % <!-- claim: peak_time_shortfall --> before the printed value at the production
time step and 11.7 % <!-- claim: peak_time_shortfall_at_finest_dt --> at the finest
step tried, needing δ larger by 5.3 % <!-- claim: delta_shift_needed_for_peak_time -->
to 6.4 % <!-- claim: delta_shift_at_finest_dt -->.

**Two printed numbers that do not reproduce**, both investigated: the
Henry-limit sorption selectivity (2649.9 <!-- claim: S_henry --> from Table 1,
against the printed 2200 <!-- claim: printed_sorp_S_henry -->), and the multicomponent-Langmuir counterfactual
(1682 <!-- claim: langmuir_SP_mean --> against the printed
800 <!-- claim: printed_mix_SP_langmuir -->), whose
structural claim does hold.

## Numerics

The steady membrane is `pymrm.newton` with `damping="monotone"` on the
logarithm of the loadings, from a profile linear in the loadings; every
production case converges directly, and `pymrm.continuation` in the feed
pressure is the comparison route. The transient is backward Euler with a
frozen-coefficient inner iteration; `pymrm.pseudo_transient` does not apply,
because the page needs the physical transient. The loadings are one
`(n_z, n_c)` array with the species last, and the steady Jacobian is
`NumJac` with a tridiagonal stencil in space.

## Reproduce

```bash
cd pages/H1.9-zeolite-membrane-maxwell-stefan-mixture
jupyter nbconvert --execute --inplace index.ipynb      # a few minutes
GALLERY_OFFLINE=1 PYTHONPATH=../../shared python -m pytest -q test_model.py
```

Nothing on the page is stochastic; the one random draw (200 states for the
friction-system check) is seeded.

## Corrections

- 2026-10-30: said the finite- and infinite-exchange models are two orders of
  magnitude apart and that Bakker's measurements sit on one side of the gap.
  The models are a factor of about 40 <!-- claim: exchange_factor_955 --> apart,
  and both measurements lie between them
  (`bakker_955_log_position`, `bakker_5050_log_position`).
- 2026-10-30: said the multicomponent Langmuir makes S_P composition-independent
  to a fraction of a per cent; the spread over the five feeds is a factor of
  1.024 <!-- claim: langmuir_composition_spread -->.
- 2026-10-30: said the nine steady-state targets are reproduced "inside the
  printed precision throughout". Measured in half-units of the last printed
  digit, only some lie within the printed rounding
  (`steady_targets_within_printed_rounding`).
- 2026-10-30: the steady grid order was fitted to errors against the finest
  solution as if it were exact, and came out above the scheme's order. From
  successive differences on a further refined ladder it is second order
  (`steady_grid_order`), and the production grid error is measured against the
  Richardson limit (`grid_rel_err_at_nz40`).
- 2026-12-23: gave Funke's pure-component selectivity (1.3 <!-- claim: measured_funke_pure -->) without the model's own
  value and divided the model's mixture value by the measured pure one. The model gives 7.4 <!-- claim: funke_pure_model --> for the pure
  components, so its own mixture enhancement is
  3.4 <!-- claim: funke_enhancement_model --> times, against
  18 <!-- claim: funke_enhancement_measured --> times measured.
- 2026-12-23: named the failure of the multicomponent Langmuir isotherm as a reason
  why the mixture selectivity exceeds the pure-component 1.73 <!-- claim: a47_sp_pure -->. The Langmuir gives a
  higher selectivity than IAST (870 <!-- claim: langmuir_SP_955_table1_capacities -->
  against 488 <!-- claim: SP_955_finite -->); the reasons are the displacement of
  methane by butane and the finite exchange.
- 2026-12-23: said that the topology of the zeolite tells whether the exchange
  coefficients are infinite, and named FAU as such a case. The review finds finite
  exchange in FAU for CH₄/CF₄, and says that guidelines for deciding in advance are
  still needed.
- 2026-12-23: said that equal saturation capacities make the multicomponent Langmuir
  exact. That holds for single-site isotherms only; for two dual-site isotherms of
  equal capacity it gives 2.4 <!-- claim: dual_site_equal_capacity_C1_gap --> times
  the methane loading of IAST.
- 2026-12-23: gave the 9.8 % <!-- claim: peak_time_shortfall --> by which the methane peak is early as refined in time.
  It is the value at the coarsest of three time steps; at the finest it is
  11.7 % <!-- claim: peak_time_shortfall_at_finest_dt -->.
- 2026-12-23: said without a condition that Bakker's data favour finite exchange.
  That holds only for the review's diffusivity ratio of 0.01 <!-- claim: D_ratio_nC4_C1 -->.
- 2026-12-23: said that the Onsager relations require L_ij = L_ji for the matrix of
  eq. (36). There Θ_sat is a separate factor, so the matrix that must be symmetric is
  Θ_i,sat L_ij, and eq. (43) with Ð_ij = Ð_ji does not meet that when the saturation
  capacities differ.
- 2026-12-23: the figure of selectivity against feed composition drew the
  pure-component 1.73 <!-- claim: a47_sp_pure --> at every composition. It holds for the 95–5 feed only; the line
  is now the pure-component value at each feed.
- 2026-12-23: called Funke's mixture the only quantitative validation in the review's
  mixture sections. Section 4.4 compares the model with measured uptake curves; it is
  the closest agreement with a measured selectivity in the sections used here.
- 2026-12-23: said that the whole separation lives on a component loading that falls
  as the pressure rises. That is so for the hexane isomers, not for methane and
  butane, where the butane loading falls only far above the feed pressure.
- 2026-12-23: gave the computed 487 as what comes through the membrane. The model
  gives it; Bakker measured 380 <!-- claim: measured_bakker_95_5 -->.
- 2026-12-27: the Reuse advice put the symmetry condition of a crystallite in place of the
  downstream face. The centre r = 0 is the first (upstream) face of `Membrane`. The gas goes in
  as `pd`, and an uptake calculation needs its own start loading (`Th_start` of `transient`).
- 2026-12-27: the Reuse advice said that `B_matrix` and the isotherm are the only
  zeolite-specific parts of `Membrane`. The limit on the occupancy is a third: with an ordinary
  Fick matrix and a `Th_sat` below the concentrations, `transient` gives wrong fluxes without an
  error.
- 2026-12-27: the Reuse advice said that the exchange coefficients barely matter for sorbates of
  similar mobility. With equal mobilities and eq. (43) they lower the flux in self-diffusion and in
  equimolar counter-diffusion by the factor 1 + θ, at most 2 (eq. (55)), and the smaller of two
  unequal opposite fluxes by more. What counts is the loading of the other species, the ratio of
  the mobilities and the ratio of the fluxes.
- 2026-12-27: the Reuse advice offered `force_continuation=True` for a case that does not
  converge. `steady` goes over to continuation by itself; the option only leaves out the direct
  solve.
- 2026-12-27: the Reuse advice said that the Langmuir with unequal capacities is wrong by more
  than an order of magnitude at high loading. For the 95–5 mixture at 100 kPa it gives
  1.8 <!-- claim: langmuir_C1_gap_feed --> times too little methane; the factor 10 is reached at
  4.0 MPa <!-- claim: langmuir_C1_gap10_MPa -->.
- 2026-12-27: said that the review states its experimental comparisons as numbers rather than
  plots. Its Figs. 26 and 29(c) plot measured points too.
- 2026-12-27: said that every check on the coupled machinery has a second route that shares no
  code with the first. The numerical thermodynamic factors use the same IAST solve.
- 2026-12-27: said that the review passes over the measured 60 for the 50–50 feed without
  comment. It concludes from the two feeds that the exchange occurs at a finite rate. Its own 202
  is 3.4 <!-- claim: bakker_5050_model_over_measured --> times the measured 60.
