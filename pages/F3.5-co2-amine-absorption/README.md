# F3.5: CO2 absorption into amine-promoted carbonate solutions

A little amine makes CO2 dissolve several times faster in
a hot potassium carbonate solution. Bosch, Versteeg and van Swaaij (1989)
computed this with a film model that keeps every reversible reaction, and
concluded that the two usual explanations, a carbamate shuttle and catalysis
of the hydration, both oversimplify. This page rebuilds that model. **With the
constants printed in the paper, all twelve enhancement factors of its Table 2
come out high, by up to 21.4% <!-- claim: E_maxdev_printed -->, and the fluxes by up to 92.1% <!-- claim: J_maxdev_printed -->; dividing one
equilibrium constant, K3 = Kw/Kc2, by 1.4585 <!-- claim: k3_scale_fitted -->, a number fitted to the results
without amine in that table, brings the fluxes without amine within 3.8% <!-- claim: Ju_maxdev_reconstructed -->.**
With $K_w$ divided and the carbamate constant $K_c$ multiplied by that number,
the enhancement factors with amine agree within 1.0% <!-- claim: E_promoted_maxdev_Kw_Kc -->, the promotion factors
within 3.0% <!-- claim: F_maxdev_Kw_Kc --> and the desorption case within 0.9% <!-- claim: desorption_F_dev_Kw_Kc -->.

- **What was fitted:** the number 1.4585 <!-- claim: k3_scale_fitted --> is fitted without amine. The place that
  meets the results with amine was chosen with those results in hand, after
  other places had been tried, so those agreements are not predictions.
- **Structure:** `S3` (1D steady BVP) + `S10` (instantaneous-equilibrium
  constraints)
- **Reference:** Bosch, Versteeg & van Swaaij (1989), Chem. Eng. Sci. 44(11)
  2735-2743, doi:10.1016/0009-2509(89)85216-9. (The catalogue's original
  citation, "Versteeg & van Swaaij (1988)", is the group's kinetics paper,
  the source of this paper's correlation (11), not the model paper.)

## Results

With Table 1 exactly as printed, every one of the twelve enhancement factors
comes out high, by up to 21.4% <!-- claim: E_maxdev_printed -->, systematically.
The paper prints no formula for E. With the usual definition J = E kL (ci − cb), its Table 2 implies a bulk dissolved CO2 above
what the printed constants give, and one rescaled constant suffices to remove
most of the difference: K3 = Kw/Kc2 (whose rescaling moves the bulk
CO2 and, through the bulk OH−, the Hatta number at once). One scalar, the root
of the mean log residual of that identity, s = 1.4585 <!-- claim: k3_scale_fitted -->,
gives:

| comparison | scalar on K_c2 | K_w divided in (3), (4), K_c multiplied |
|---|---|---|
| **unpromoted flux J_u (4 values), headline** | **3.8% <!-- claim: Ju_maxdev_reconstructed -->** | the same |
| unpromoted E (4 values) | 0.6% <!-- claim: Eu_maxdev_reconstructed -->, see below | the same |
| promoted E, DEA + HDA (8 values) | 7.6% <!-- claim: E_promoted_maxdev_reconstructed --> | 1.0% <!-- claim: E_promoted_maxdev_Kw_Kc --> |
| promotion factors F (8 values) | 5.6% <!-- claim: F_maxdev_reconstructed --> | 3.0% <!-- claim: F_maxdev_Kw_Kc --> |

Largest deviation (model − paper)/paper. The fit and the place are explained below.

**Read the E_u number with care.** The scalar is fitted to
cb = ci − J/(E kL), so it consumes the printed fluxes *and* the printed
enhancement factors. The identity does not admit one scalar exactly: the four
per-condition scalars spread by 5.0% <!-- claim: k3_scale_spread_per_condition -->
(n = 4 conditions), and that residual lands in the flux, because the fitted cb
sits in E's denominator and makes E less sensitive to s than J is. The four
E_u deviations are one offset repeated, not four independent agreements;
refitting to E_u alone gives 1.4735 <!-- claim: k3_scale_refitted_to_Eu -->. The
flux is the metric to read.

**Where the scalar sits.** The number is fitted without amine. The place is
chosen with the results with amine in hand, after other places had been tried.
K_w stands in three places: K_3 = K_w/K_c2, K_B = K_w/K_p and
K_eq = K_c K_c1 K_w/K_p. On K_c1 instead of K_c2 the scalar fixes the bulk CO2
but not the OH−, and E_u stays 19.8% <!-- claim: Eu_max_branch_Kc1 --> high: rejected. On K_w or on K_c2 every
quantity without amine is identical. The results with amine separate them. K_c2
puts the desorption promotion factor at -12.0% <!-- claim: desorption_F_dev --> from the paper's, and its HDAH+ is up to
45% <!-- claim: fig_AmH_maxdev_Kc2 --> above Figures 2 and 4. K_w divided in all three places misses a promotion factor by 8.6% <!-- claim: Fmax_branch_Kw -->.
K_w divided in the equilibria (3) and (4) only, with K_c multiplied by the same
number so that K_eq keeps the value of the printed constants, meets Table 2 within
3.8% <!-- claim: table2_maxdev_Kw_Kc -->, the desorption case within 0.9% <!-- claim: desorption_F_dev_Kw_Kc --> and the bulk compositions of Figures 2 to
4 within 11% <!-- claim: fig_bulk_maxdev_Kw_Kc -->. The same follows when K_c1 and k_OH are divided and K_c is
multiplied by the number. So the results with amine are met when K_c2 and K_eq
keep their printed values, and they do not tell these two repairs apart. Why the
constants differ is not known. The figure readings await the maintainer's review.
The page's code keeps the scalar on K_c2 for its later studies, because the
results without amine do not depend on the place; the Reuse section of the
notebook says how to put it on K_w and K_c.

**A route that uses no enhancement factor at all:** the unpromoted bulk CO2
read off Figures 2, 3 and 4 implies a mean scalar of
1.445 <!-- claim: s_from_figures_mean -->. The figure readings are a
cross-check *pending maintainer visual review*; no dataset is shipped. They
pass two charge balances, each to at most 5e-3 <!-- claim: fig_charge_dev_unpromoted_max -->
(unpromoted) and at most 5e-3 <!-- claim: fig_charge_dev_promoted_max -->
(promoted).

**The desorption case.** The paper states two numbers for the desorption case
of its Figure 4: a promotion factor of 3.81, and that the amine "lowers the
driving force for desorption by about one third". The fit used neither.

| constants | promotion factor, deviation | cut of the driving force |
|---|---|---|
| as printed | -2.3% <!-- claim: desorption_F_dev_printed_constants --> | 34.7% <!-- claim: desorption_drive_cut_printed_constants --> |
| scalar on K_c2 | -12.0% <!-- claim: desorption_F_dev --> | 39.1% <!-- claim: desorption_drive_cut --> |
| same scalar on K_w | -4.8% <!-- claim: desorption_F_dev_Kw --> | 34.6% <!-- claim: desorption_drive_cut_Kw --> |
| K_w divided in (3), (4), K_c multiplied | +0.9% <!-- claim: desorption_F_dev_Kw_Kc --> | 35.3% <!-- claim: desorption_drive_cut_Kw_Kc --> |

The paper's Figure 4 and its Table 2 give the same cut, a little over one
third (printed on the page). So this case argues against placing the scalar on
K_c2, not against the scalar on K_w. It does not call for the scalar either:
the printed constants meet both numbers. What they miss is the bulk CO2 itself,
with and without amine, which Figure 4 shows well above them. With K_w divided in
(3) and (4) and K_c multiplied, both numbers are met. The place was chosen with
these results in hand.

## Validation

Ranked by what each check can catch. Every one has a row in the notebook's
break table that fails it.

- **Pseudo-first-order film** against its closed form over a Hatta sweep
  from a reaction layer ten times the film down to 1/300 of it, at most 1e-4 <!-- claim: pfo_max_rel_err --> relative; the check that
  resolves the reaction layer. Grid doubling moves E of the stiffest case by at
  most 1e-4 <!-- claim: grid_delta -->, a further decade of k_inst by at most
  1e-4 <!-- claim: kinst_delta -->, and the E of all eight cases with amine by at most
  1e-3 <!-- claim: kinst_delta_promoted_max -->.
- **Van Krevelen-Hoftijzer**, an external approximation, within at most
  1e-3 <!-- claim: vkh_dev --> at the DEA Hatta number, nothing tuned to it.
- **Penetration instead of film.** The same network as a Higbie penetration
  model (backward Euler on a geometric time grid, `newton` per step) gives E
  larger by up to 11.3% <!-- claim: pen_vs_film_max --> at n_t = 640; the time
  orders lie between 0.9 and 1.1 <!-- claim: pen_time_order --> on the ladder
  160 to 1280 (finest successive difference at least
  1e3 <!-- claim: pen_ladder_over_newton_tol --> times the Newton tolerance), and
  the Richardson limit from the finest triple is
  11.57% <!-- claim: pen_vs_film_max_richardson -->, and the finest level, n_t = 1280,
  falls short of it by 1.3e-3 <!-- claim: pen_richardson_error_estimate -->.
  With the scalar fitted on the film, the penetration model differs from Table 2
  by up to 17.8% <!-- claim: pen_vs_table2_max -->, against 7.6% <!-- claim: E_promoted_maxdev_reconstructed --> for the film; the film model is the one
  that the paper's section 4.2 names.
- **Consistency checks, true by construction:** physical absorption E = 1 to at
  most 1e-9 <!-- claim: physical_E1 -->; a dimensionless two-species assembly
  sharing grid and operators, at most 1e-6 <!-- claim: second_order_cross -->;
  the reversible-to-irreversible collapse, at most
  1e-4 <!-- claim: collapse_residual -->. Carbon-flux uniformity (at most
  1e-8 <!-- claim: carbon_flux_closure -->), the amine flux (at most
  1e-8 <!-- claim: amine_flux_closure -->) and the charge flux (at most
  1e-8 <!-- claim: charge_flux -->) test the
  stoichiometry matrix, not the diffusivities; electroneutrality, at most
  1e-9 <!-- claim: electroneutrality -->, tests the equal ion diffusivities.
- **Physical bounds:** all 12 <!-- claim: cases_below_ceiling --> cases lie below
  their instantaneous-reaction ceiling; the gas-side share of the resistance is
  at most 1e-4 <!-- claim: gas_side_fraction -->, which licenses the Dirichlet
  interface. The printed F agree with the ratios of printed fluxes to at most
  5e-3 <!-- claim: table2_F_vs_Jratio_maxdev -->, print rounding.

## What pymrm adds

The 1989 calculation was a dedicated research code; here it is `model.py` on
pymrm operators: `construct_grad` with per-species boundary conditions on a
graded grid, `construct_div`, `NumJac` on the pointwise reaction network and
`newton` with bounds, continued in k_inst, with the flux read from the
face-flux operator. The same classes run absorption, desorption and the
penetration variant (`newton` per backward-Euler step), and reduce to the
classical limits on demand; `pymrm.checks` supplies the roots of both fits and
the time-refinement orders. The model itself is the paper's: no improvement
is claimed. What the reimplementation adds is the forensic reading of the
parameter set above, with the numbers it does not reach, and the penetration
variant.

## Data

**Provenance tier 6: reproduction, not validation.** The paper has no
measurements of its own; Table 2 is the authors' own numerics, and the
experimental values in Table 3, from Savage et al. (1984), print as "±4" and
"±6" (read as about 4 and about 6).
Both tables are transcribed from 600 dpi page renders (the scan's OCR drops
exponents) with the transcription checks described in the sidecars.

## Corrections

- 2026-08-05: the film-vs-penetration difference was published as "~10.5%" from a single run at n_t = 160. Backward Euler is first order in n_t; the difference is 11.3% <!-- claim: pen_vs_film_max --> at n_t = 640 and extrapolates to 11.57% <!-- claim: pen_vs_film_max_richardson -->.
- 2026-08-05: the carbon- and amine-flux closures were described as "genuine" because "they mix the three different diffusivities". Every reaction conserves carbon and the amine count, so the closures hold for any set of diffusivities; they test the stoichiometry matrix.
- 2026-11-17: stated that physical_E1, second_order_cross, collapse_residual, charge_flux and electroneutrality "have no break row and none is constructible". Each now has one: the film made thicker than D_CO2/k_L, one amine per CO2 in reaction (2), the K_eq scan stopped early, the stoichiometry rows and a halved D(HCO3−).
- 2026-11-17: stated "Electroneutrality (2.8e-11) and charge flux (1.1e-9) are algebraically guaranteed by the equal ion diffusivities". The charge flux vanishes for any diffusivities, because every reaction conserves charge and only neutral CO2 crosses the interface; only electroneutrality needs the equal ion diffusivities.
- 2026-12-23: stated that the paper "ended" or "settled" the argument between shuttle and homogeneous catalysis. The paper does not say so: it finds a discussion about the two extreme models of little use for understanding the real process, and concludes that both mechanisms oversimplify.
- 2026-12-23: stated, without naming the amine, that both mechanisms operate at once. The paper finds this for HDA; for DEA, at the condition of its Figure 3, it finds the shuttle and no increase of the hydration.
- 2026-12-23: stated that the desorption case is evidence against the reconstruction and that the paper contradicts itself there. It argues against the scalar on K_c2: on K_w the cut of the driving force is met and the promotion factor is off by -4.8% <!-- claim: desorption_F_dev_Kw -->, against -2.3% <!-- claim: desorption_F_dev_printed_constants --> with the constants as printed. The paper's text, Figure 4 and Table 2 agree on the cut.
- 2026-12-23: stated that the paper rejects its eq. (14) as well as its eq. (15). Its section 5.3 rejects eq. (15) only; eq. (14) is the maximum shuttle factor of Savage et al. (1984).
- 2026-12-23: the reuse advice was to add another amine as a row of the Table 1 CSV, and to set K_c = 0 for a tertiary amine, which would then not promote. Neither runs: the constants go into the parameter dictionary, and K_c must be small but not zero. A tertiary amine that is a strong base still promotes in the model.
- 2026-12-25: stated "Where the factor belongs stays open", with the promotion factors preferring K_c2 and the desorption case K_w. A place that meets both exists: K_w divided in the equilibria (3) and (4) and K_c multiplied by the same number, so that K_eq keeps its printed value. The promotion factors then agree within 3.0% <!-- claim: F_maxdev_Kw_Kc --> and the desorption case within 0.9% <!-- claim: desorption_F_dev_Kw_Kc -->. The place was chosen with those results in hand.
- 2026-12-25: stated that the page reproduces "its concentration profiles" and that it predicts "the bulk compositions the three figures show". It compares the bulk ends of three figures. On K_c2 the carbamate comes out up to 39% <!-- claim: fig_carbamate_maxdev_Kc2 --> low and HDAH+ up to 45% <!-- claim: fig_AmH_maxdev_Kc2 --> high; on K_w in (3), (4) with K_c multiplied every bulk composition read is met within 11% <!-- claim: fig_bulk_maxdev_Kw_Kc -->.
- 2026-12-25: stated that the hydration enhances absorption "but not by much". Table 2 of the paper gives enhancement factors of more than ten without amine, and the paper says that considerable enhancement already occurred in the unpromoted solutions (p. 2737).
- 2026-12-25: stated that k_2 of HDA is "consistent with the paper's own correlation (11)". The printed k_2 of DEA and of HDA are both 4.09 <!-- claim: k2_over_eq11 --> times correlation (11) at the pK_a of the K_p of Table 1; the paper takes them to vary with the ionic strength in proportion to k_OH (p. 2737).
- 2026-12-25: stated that the two-row value of the bulk CO2 at a loading of 0.4 is "definition-free". It uses the definition of E and one shared bulk state; k_L cancels.
- 2026-12-25: stated "The paper's own identity J = E kL (ci − cb)". The paper prints no formula for E. With the usual definition, its Table 2 implies a bulk dissolved CO2.
- 2026-12-25: stated that the penetration result does not "hinge on the film idealisation". The penetration model differs from Table 2 by up to 17.8% <!-- claim: pen_vs_table2_max -->, the film by 7.6% <!-- claim: E_promoted_maxdev_reconstructed -->.
- 2026-12-25: stated "and the fluxes by more" than the enhancement factors. With the printed constants the fluxes are up to 92.1% <!-- claim: J_maxdev_printed --> high, the enhancement factors up to 21.4% <!-- claim: E_maxdev_printed -->.

## Files

| file | contents |
|---|---|
| `index.py`, `index.ipynb` | the page (paired by jupytext) |
| `model.py` | bulk speciation, the film and penetration models, closures and limits |
| `test_model.py` | fast offline checks of `model.py` |
| `data/bosch1989-table1-parameters.csv` | Table 1, every constant |
| `data/bosch1989-table2-results.csv` | Table 2, the paper's numerical results |
| `agreement.json` | every claim, written by the notebook |

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```
