# J2.12: Gunawan, Fusman and Braatz (2004): high-resolution schemes on a crystal-size axis

Growth moves crystals along a size axis, so a population balance needs a scheme for convection. The page rebuilds the error table of a published comparison of such schemes for a steady crystallizer, finds which cell face makes its largest entry, and shows what to do at that face.

- **Structures:** `S11` (population balance in the crystal size), `S5` (convective face flux, upwind against limited)
- **Reference:** R. Gunawan, I. Fusman and R. D. Braatz, AIChE J. 50(11), 2738-2749 (2004), doi `10.1002/aic.10228` (journal page = PDF page + 2737). LeVeque (2002), which the paper cites for its schemes, was not consulted.
- **Data:** Tables 5, 8 and 9 as printed (tier 2); Figs. 3a and 7, DIGITISED model curves of the paper (tier 4), for two comparisons only; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A crystallizer model must carry a crystal size distribution through size space without smearing it, and numerical schemes for this are ranked by their error on test problems. For a steady crystallizer Table 9 of Gunawan, Fusman and Braatz (2004) gives their high-resolution scheme an average error over 200 <!-- claim: t9_factor_indep --> times smaller than the classical Lax-Wendroff scheme. **Rebuilt from the printed equations, that factor comes from one cell face: with the zero density that the paper sets below zero size, the correction term of Lax-Wendroff becomes an inflow of crystals at zero size, and the limiter of the high-resolution scheme switches this term off there.** Switched off at that one face, the Lax-Wendroff error falls from 9.2e-10 <!-- claim: c1_lw_indep --> to 3.7e-13 <!-- claim: c2_closed_indep -->; left on there in the high-resolution scheme, that error rises from 4.0e-12 <!-- claim: c1_hr_indep --> to 8.7e-10 <!-- claim: c2b_open_indep -->. So on this smooth distribution (Example 4, Courant number 0.0017 <!-- claim: courant -->) the table shows how each scheme treats the jump at zero size and not how accurate it is at larger sizes; for sharp seeds the limiter is needed, as the paper says.

The number of cells (`2000`) and the densities at cell centres are not printed. They are deduced: with them all six entries of the table return within one unit of the last printed digit (1997 <!-- claim: c1_n_low --> to 2002 <!-- claim: c1_n_high --> cells do so as well). A *face* is the border between two size cells; a *limiter* reduces the correction term where the distribution is not smooth; the *Courant number* is the part of a cell that a crystal grows in one time step.

- **What the paper says of the cause.** It attributes the small crystals of Lax-Wendroff to numerical dispersion associated with the antidiffusion term (pp. 2744 and 2747), and for Example 1 it names the boundary condition at zero size (p. 2743). The page shows at which face the term acts in Example 4.
- **The extra crystals in closed form.** At steady state on a fine grid the number of crystals is 2/(1 + Courant number) times the exact one; at `400 s` in Example 4 it is 1.92 <!-- claim: c5_lw_number_indep --> times (size-independent growth). A finer grid at the same Courant number does not remove them.
- **No ranking the other way round.** With the face closed the Lax-Wendroff error is smaller than the high-resolution entry, but that is the next face: with the limiter off on both, the two schemes are equally accurate here.
- **Nucleation as inflow.** A steady pymrm balance with the nucleation rate as inflow has an error of 2.73e-13 <!-- claim: c6_error_indep -->; with the zero density of the paper it differs from the high-resolution entry by at most 2 % <!-- claim: c7_gap -->. So that entry is mostly a boundary error too.
- **Order for growth that depends on size.** With cell means (Eq. 3) and the grid refined at a fixed Courant number, Eq. 10 without limiter is first order and Eq. 11 second order in the first moment, for two growth laws. This differs from pp. 2740, 2741 and 2743. It does not affect Table 9.
- **Where the limiter is needed.** For a box seed Lax-Wendroff gives negative densities and the high-resolution scheme has the smaller error in all 8 <!-- claim: c14_wins --> runs.
- **For your own balance:** let only nucleation enter at zero size, give a limiter the density `B0/G(0)` there, and compare the number of crystals with nucleation and outflow (`model.number_balance`). That check finds crystals that enter through a face, not smearing.
- **Misprints and limits.**
  - Eq. 34 (p. 2744), the seed of Example 2, is negative at every size as printed; the rounding of its coefficients allows both signs. With the initial solute concentration not printed, Examples 2 and 3 are not rebuilt.
  - Example 1 does not return: the largest error from the printed inputs is 0.110 <!-- claim: ex1_eq10 --> for Eq. 10 against the printed `1.37`.
  - The axes of Figs. 11 and 12 (p. 2747) print a length in cubic micrometres.
  - One size coordinate only; nothing here concerns two dimensions, splitting or run times.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the printed schemes, the steady state of the unlimited scheme, the order and box tests, the pymrm balance `SizeBalance`, and `march` and `number_balance` for reuse), `test_model.py`, `data/` (the printed tables, the digitised curves and the check values, each with a provenance sidecar).
