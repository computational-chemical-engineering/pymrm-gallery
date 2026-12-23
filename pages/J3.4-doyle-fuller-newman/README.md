# J3.4: Doyle–Fuller–Newman lithium/polymer/insertion cell (P2D)

The 1993 pseudo-two-dimensional cell model that every physics-based lithium-ion
battery model descends from, rebuilt in pymrm from the paper, including the one
transport property the paper never prints.

**Solved with a constant conductivity recovered from the paper's own dimensionless
groups, with the factor 2 in the concentration term of the potential equation (Eq. 5)
that the authors added in an erratum in 2018, and with the porosity exponent that
the paper's own figures select, the model follows the paper's four discharge curves
with a mean absolute deviation of 25.5 <!-- claim: discharge_pooled_mad_mV -->
mV; no parameter value is fitted. It loses too much voltage on discharge and on charge, and at the same current
density about 3 <!-- claim: charge_to_discharge_bias_I10 --> times as much on charge. The cause is not
identified: a doubled conductivity (8.5 <!-- claim: alt_kappa_x2_mad_mV --> mV) and a tenfold
exchange current density at the lithium (7.7 <!-- claim: alt_i01_x10_mad_mV --> mV) fit the
discharge curves about equally well, and the paper's printed values exclude both.
Eq. 5 as first printed, without that factor, comes closer on discharge and on charge, so the
published curves may have been computed with it. Those curves are simulations, so none of this is
a test against experiment.**

- **Structures:** `S8` (coupled multi-phase transport with electroneutrality),
  `S10` (porous electrode with a distributed interfacial reaction)
- **Reference:** Doyle, Fuller & Newman (1993), *J. Electrochem. Soc.* **140**(6)
  1526–1533, doi:10.1149/1.2221597
- **Runtime:** about 5 minutes

## Provenance: tier 6, not experimental

**Figure 2 contains no measured points.** Every curve on it (charge,
open-circuit and four discharges) is the authors' own simulation; the text cites
measured discharge curves by reference only and plots none. This was confirmed
by the gallery maintainer on review of the original figure. The page is a
reference-solution reproduction in the sense of `D2.2`. Do **not** describe it as
validated against experiment.

## Agreement

| what | pymrm | paper |
|---|---|---|
| Eq. 16 against the plotted open-circuit curve | 3.25 <!-- claim: ocp_eq16_mad_mV --> mV mean abs. dev. | digitisation good to about `3 mV` |
| four discharge curves, every digitised point in range | 25.5 <!-- claim: discharge_pooled_mad_mV --> mV pooled, bias -23.8 <!-- claim: discharge_pooled_bias_mV --> mV | |
| *u* at the `1.9 V` crossing, all four currents | short by 0.023 <!-- claim: u19_shortfall_mean --> on average, 0.014 <!-- claim: u19_shortfall_min --> to 0.031 <!-- claim: u19_shortfall_max --> | |
| charge curve | 65.1 <!-- claim: mad_charge_mV --> mV mean abs. dev., bias 64.9 <!-- claim: charge_bias_mV --> mV | |
| *S*_c (Eq. 26) at *I* = 10 | 1.02e-4 <!-- claim: S_c_at_I10 --> | `1.0e-4` |
| *S*_s (Eq. 27) at *I* = 10 | 0.153 <!-- claim: S_s_at_I10 --> | `0.15` |
| σ/κ | 2.1e5 <!-- claim: sigma_over_kappa --> | of order `1e5` |
| *u* at the `1.7 V` cutoff, *I* = 10 | 0.831 <!-- claim: u_at_cutoff_I10 --> | `0.84` stated; 0.821 <!-- claim: u17_I10_digitised --> digitised |
| optimum cathode porosity | 0.591 <!-- claim: porosity_optimum --> | `0.60` |
| utilisation at that optimum | 0.928 <!-- claim: u_at_optimum --> | `0.97` |
| short-time salt at the lithium face against the semi-infinite solution | 0.83 <!-- claim: short_time_face_dev_mean --> mol/m³ mean | |

Numerically: the spatial error of the production grid in the cell potential at
`u = 0.5` is 0.028 <!-- claim: grid_error_mV --> mV (second order), the step
error 0.27 <!-- claim: dt_spread_mV --> mV (first order), each from its own nested
ladder with the other axis fixed. On the headline itself the step dominates: the
production steps leave the pooled deviation 0.8 <!-- claim: headline_dt_error_pooled_mV -->
mV below its zero-step limit, and the `I = 20` deviation 1.9 <!-- claim: headline_dt_error_I20_mV --> mV. Both are small against the model-figure
deviation.

## What the identities test

Three numbers on the page are identities of the scheme, each exact for the
interior physics and each testing one thing:

- **Total salt** is constant to below 1e-12 <!-- claim: salt_conservation_drift -->.
  With the salt flux zero at both ends, `sum(dx * div N)` telescopes to zero for
  any interior flux, so the migration term, the transference number and the
  reaction coupling cannot move it (structural, measured under all three). What
  it tests is the two salt-flux boundary conditions.
- **Faraday's law**: the utilisation computed from the state equals the charge
  passed, to below 1e-12 <!-- claim: faraday_gap -->. It is the only check that
  sees the pore-wall current entering the solid balance differently from the
  charge balance.
- **The mean pore-wall flux** equals `-I/(F a δ_c)` at any time. It sees the
  current in the charge balance differing from the one reported.

The check that sees the electrolyte physics is the short-time comparison at the
lithium face: no conductivity in it and nothing fitted. A control run with the
transference number held constant, where the semi-infinite solution is exact,
agrees to below 0.2 <!-- claim: short_time_control_dev_max_10s --> mol/m³ up to
`10 s`; what remains in the page's own run is the concentration dependence of
`t0+`.

## The gap in the paper, and how it is closed

**Appendix A never gives the conductivity.** It says the conductivity of
PEO-LiCF₃SO₃ "was fit to a third-order polynomial" and cites its source; the
coefficients appear nowhere in the article and there is no figure of κ against
*c*. The salt diffusivity, the solubility limit and the transference-number fit
are all printed. The conductivity is not.

It is recovered by inverting the paper's own Eqs. 28 and 29, which contain
(1/κ + 1/σ) and whose values the paper prints. The two routes give
κ_eff = 7.97e-3 <!-- claim: kappa_eff_from_eq28 --> and 6.72e-3 <!-- claim: kappa_eff_from_eq29 --> S/m, 18.7 <!-- claim: kappa_route_spread_pct -->
% apart, and both put σ/κ at the paper's order of magnitude. What cannot be
recovered is the *concentration dependence*. The paper places the conductivity
maximum near the initial concentration, so with the factor 2 its κ(*c*) would
increase the polarisation, not remove the deviation; with the printed factor, whose
crossings are late, it would act in the right direction. Neither is computed here.

## The deviation has no identified cause

The deviation follows the sign of the current, as ohmic, kinetic and concentration
overpotentials all do. One missing series resistance would act equally on charge
and discharge, and the bias on charge is the larger by the factor in the opening.
Doubling κ or raising the lithium exchange current density tenfold brings the
discharge curves to the deviations given there, but leaves a charge bias of
38.5 <!-- claim: alt_kappa_x2_charge_bias_mV --> and 31.0 <!-- claim: alt_i01_x10_charge_bias_mV --> mV. The curves do not
separate the two. The deviation is not uniform along a curve either: every `1.9 V`
crossing comes early, but at `1.7 V` the model is late on 2 <!-- claim: u17_beyond_figure_count -->
of the three curves drawn that far.

## Two ambiguities in the printed model

1. **The Bruggeman exponent in the cathode salt flux.** Table I writes the flux
   as `∇·(εD∇c)` while the text defines `D_eff = Dε^0.5`. Read together they give
   `Dε^1.5`, which exhausts the electrolyte at `u` = 0.193 <!-- claim: brug_eps15_u_salt_out_I10 --> at `I = 10`, contradicting the
   paper's own Figure 3, and puts the `1.9 V` crossing at 0.38 <!-- claim: brug_eps15_ratio_min --> to 0.62 <!-- claim: brug_eps15_ratio_max -->
   of the published utilisation (mean |Δu| 0.294 <!-- claim: brug_mean_du_eps15 -->
   against 0.023 <!-- claim: u19_shortfall_mean -->). Dropping the correction
   entirely overshoots at `I = 10`, 13 and 20 (mean |Δu| 0.086 <!-- claim: brug_mean_du_eps0 -->). The page uses `Dε^0.5`.
2. **A missing factor ν = 2 in Eq. 5.** The authors corrected it themselves in 2018
   (erratum, *J. Electrochem. Soc.* **165**(11) X13, doi:10.1149/2.1181811jes): the
   equation "includes a typographical error" and lacks a factor 2 on the gradient of
   ln c; they thank Edmund Dickinson and Gareth Hinds for the notice. The factor also
   follows from thermodynamics: at zero current the equation must reproduce the
   emf of a lithium concentration cell, which is (2RT/F)∫(1−t⁰₊)dln c for a 1:1 salt.
   The page uses the corrected form for these reasons, not because the
   figure does. **Figure 2 leans towards the printed factor**: it gives a smaller
   deviation on discharge (18.2 <!-- claim: nu1_mad_mV --> against
   25.5 <!-- claim: discharge_pooled_mad_mV --> mV) and on charge (21.7 <!-- claim: nu1_mad_charge_mV -->
   against 65.1 <!-- claim: mad_charge_mV --> mV), and a utilisation at a porosity of `0.60` of
   0.966 <!-- claim: nu1_u_at_porosity_060 --> against 0.928 <!-- claim: u_at_porosity_060 -->, where the paper
   states `0.97`. Against it: it puts the `1.9 V` crossings late, by
   0.026 <!-- claim: nu1_u19_bias --> on average (the factor 2 puts them early by
   0.023 <!-- claim: u19_shortfall_mean -->), and the `1.7 V` cutoff at
   0.892 <!-- claim: nu1_u_at_cutoff_I10 -->, where the paper states `0.84` and the corrected form
   gives 0.831 <!-- claim: u_at_cutoff_I10 -->. The two bracket the published `1.9 V` crossings at
   every discharge current; on charge both are over-polarised, the printed version
   by a third as much (bias 21.3 <!-- claim: nu1_charge_bias_mV --> against 64.9 <!-- claim: charge_bias_mV -->
   mV). The published curves may therefore have been computed with Eq. 5 as
   printed. That is an inference; neither the paper nor the erratum, which calls the
   error typographical, says which form was computed.

## What the page adds

The porosity optimisation the paper reports in one sentence, swept over the
window it discusses and refined by a bounded maximisation: the maximum lies at a
porosity of 0.591 <!-- claim: porosity_optimum -->, equal to the paper's `0.60`
within the flatness of the maximum, with the loss above the optimum the larger at equal distance,
0.0216 <!-- claim: loss_above_015 --> against 0.0163 <!-- claim: loss_below_015 --> at `0.15`. No new physics: the model is theirs, unchanged.

## Corrections

- 2026-12-23: gave thermodynamics as the only ground for the factor 2 in Eq. 5. The authors
  had added it in an erratum of 2018 (doi:10.1149/2.1181811jes), which the page did not
  name. The page always used the factor, so no number changes.
- 2026-12-22: gave the opposite biases on charge and discharge as "the
  signature of a series resistance, not of the kinetics or the open-circuit
  potential", and the constant conductivity as the likely reason. The sign excludes only the
  open-circuit potential. The bias at the same current density is 3.0 <!-- claim: charge_to_discharge_bias_I10 -->
  times as large on charge, which no single series resistance gives, and a κ(*c*)
  with its maximum near the initial concentration would increase the deviation with
  the factor 2 in Eq. 5 that the page uses. No
  cause is identified.
- 2026-12-22: printed the salt flux with the coefficient "\epsilon D_{\rm eff}", as if it
  were Table I's. Table I prints `εD`, and the equation solved on the page has
  `D_eff = Dε^0.5` with no further `ε`. The computed results always had this form.
- 2026-12-22: read the 10 s and 20 s curves of Fig. 4 at the lithium face as `1100` and
  `1150 mol/m³`. Read at 600 ppi and extended over the axis line they meet it at `1113` and
  `1155 mol/m³` (error `2`), and the model lies within `5 mol/m³` of both. The count of times
  beyond `5 mol/m³`, given as 4, is 3 <!-- claim: fig4_beyond_reading_count --> of five, and it is
  fragile: 2 or 3 for readings that agree within their error. Only the difference at
  `1 s` is clear of it.
- 2026-12-22: gave the matrix ohmic drop added to the cell potential as
  "$I\delta_c/2\sigma$". For a uniform reaction, averaged over the electrode, it is
  `Iδ_c/3σ`. The difference is tens of nanovolts at the matrix conductivity of
  Table II, so no printed number moves.
- 2026-11-04: said of the short-time check "Mean 7.7 mol/m3 over five times, no
  conductivity in it and nothing fitted". The model value was read at the centre
  of the first cell, which sits 5.8 <!-- claim: short_time_first_cell_offset_mean -->
  mol/m³ below the lithium face at the page's grid, and the steps were the
  production ones. Read at the face under the boundary condition, with the steps
  refined 16-fold, the mean deviation is 0.83 <!-- claim: short_time_face_dev_mean --> mol/m³, nearly all of it the
  concentration dependence of `t0+`.
- 2026-11-04: listed the paper's side of the short-time comparison as "Fig. 4 to ±5",
  a hand read's precision, as if model and figure agreed to it. The model's face
  value differs from the figure by up to 12.2 <!-- claim: fig4_dev_max --> mol/m³, at `1 s`.
- 2026-11-04: said "The porosity optimum is found at 0.60, exactly where the paper
  puts it". That was the largest node of a scan in steps of `0.05`; the maximum,
  refined by a bounded maximisation, is at 0.591 <!-- claim: porosity_optimum -->.
- 2026-11-04: said "the penalty for being below the optimum is far steeper than for
  being above it". At equal distance from the optimum the loss is larger above it,
  0.0216 <!-- claim: loss_above_015 --> against 0.0163 <!-- claim: loss_below_015 --> at `0.15`.
- 2026-11-04: said "every transport-limited crossing arrives 2–3 percentage points
  of utilisation early, at every current". The shortfalls in utilisation are 0.014 <!-- claim: u19_shortfall_min --> to 0.031 <!-- claim: u19_shortfall_max -->.
- 2026-11-04: said "the 1.9 V crossing comes out at a third to a half of the
  published utilisation at every current" for `Dε^1.5`. It is 0.38 <!-- claim: brug_eps15_ratio_min --> to 0.62 <!-- claim: brug_eps15_ratio_max -->
  of it.
- 2026-11-04: said "the charge curve is over-polarised by 64 mV in the opposite
  direction". With the face values and the march ending at the exhausted-solid
  state, the mean absolute deviation is 65.1 <!-- claim: mad_charge_mV --> mV and
  the bias 64.9 <!-- claim: charge_bias_mV --> mV.
- 2026-11-04: called total salt conservation "the cleanest check on the page". It is an
  identity of the scheme for any interior flux and tests only the two salt-flux
  boundary conditions.
