# D1.8: Flow near the wall of a packed tube: closed velocity formula, Brinkman equation and measured voidage (Vortmeyer and Schuster 1983)

Vortmeyer and Schuster (1983) computed velocity profiles in packed tubes from the Brinkman equation with the Ergun drag law and a smooth averaged voidage, and condensed them into a closed formula. Giese et al. (1998) measured profiles and voidage inside such beds. The page compares the formula and the equation with these measurements by one number: the share of the flow within half a particle diameter of the wall.

- **Structures:** `S3` (boundary-value problem over the radius), `S10` (the pressure gradient as an unknown fixed by the mean velocity)
- **Reference:** D. Vortmeyer and J. Schuster, Chem. Eng. Sci. 38(10), 1691-1699 (1983), doi `10.1016/0009-2509(83)85026-X` (journal page = PDF page + 1690)
- **Other sources read:** M. Giese, K. Rottschäfer and D. Vortmeyer, AIChE J. 44(2), 484-490 (1998), doi `10.1002/aic.690440225`; A. de Klerk, AIChE J. 49(8), 2022-2029 (2003), doi `10.1002/aic.690490812`
- **Data:** DIGITISED (tier 4): voidage, velocities and calculated peaks of Giese et al. (Figs. 2a, 3, 7c), drawn velocity peaks and voidage curves of Vortmeyer and Schuster (Figs. 5, 6, 8, 16, 17); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Near the wall of a packed tube the packing is loose, and the gas or liquid runs faster there. For a bed of spheres in a tube `9.3` particle diameters wide, the closed velocity formula of Vortmeyer and Schuster (1983) sends 33 % <!-- claim: share_formula_min --> to 47 % <!-- claim: share_formula_max --> of the flow through the outer half particle diameter; the profiles that Giese et al. (1998) measured inside such a bed give 20 % <!-- claim: share_markers_min --> to 25 % <!-- claim: share_markers_max --> (integrated here from their figure), so that at the same points the formula gives 1.5 <!-- claim: n1_formula_ratio_min --> to 1.9 <!-- claim: n1_formula_ratio_max --> times the measured share. The equation behind the formula, solved with the voidage measured in that bed and the effective viscosities that Giese et al. fitted to these profiles, comes within about `25 %` of it. So take the wall flow of a narrow tube from the equation with a voidage curve that has its minimum near half a particle diameter and such a raised viscosity, not from the closed formula.**

- **What makes the difference.** With the viscosity of the fluid, the equation gives 1.49 <!-- claim: v_ratio_min --> to 1.99 <!-- claim: v_ratio_max --> times the measured share with the averaged voidage of Vortmeyer and Schuster and 1.13 <!-- claim: bed_fluid_ratio_min --> to 1.52 <!-- claim: bed_fluid_ratio_max --> times with the measured voidage. The fitted viscosities bring that to 0.97 <!-- claim: n2_bed_fitted_ratio_min --> to 1.22 <!-- claim: n2_bed_fitted_ratio_max -->. De Klerk's correlation with the same viscosities gives 1.21 <!-- claim: deklerk_fitted_ratio_min --> to 1.39 <!-- claim: deklerk_fitted_ratio_max -->; with the viscosity of the fluid up to 1.74 <!-- claim: deklerk_fluid_ratio_max --> (at Reynolds number `532`), more than the closed formula there.
- **Viscosity alone** does not repair the averaged voidage: it would need 13.2 <!-- claim: n3_needed_V_min --> to 24.2 <!-- claim: needed_V_max --> times the fitted viscosity.
- **Limits.** The viscosities were fitted to these profiles; one bed, one tube ratio. The two measured cross-sections differ from their mean by up to 18 % <!-- claim: section_spread -->, and the reading error of the voidage puts the last ratio between 0.79 <!-- claim: bed_error_min --> and 1.39 <!-- claim: bed_error_max -->. Counterexample: for deformed spheres at Reynolds number `185` the closed formula is close and the equation low.
- **The maximum at a quarter of a diameter** is what the paper found numerically (p. 1694) and fitted the formula to. The converged solution puts it at 0.186 <!-- claim: n4_solved_max --> to 0.102 <!-- claim: solved_z_min --> diameters at the conditions of Figs. 8 and 16; cause not established.
- **Misprints.** Vortmeyer and Schuster: Eq. 4, Eq. 18b (sign), Eq. 23 (signs). Giese et al.: the caption of Fig. 7 exchanges panels (a) and (c).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (voidage curves, closed formula, `WallFlow` solved by `pymrm.newton`, the marker rule, the limits), `test_model.py`, `data/` (five digitised sets and the check values, each with a provenance sidecar).
