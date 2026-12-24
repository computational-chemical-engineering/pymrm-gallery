# J2.12: Gunawan, Fusman and Braatz (2004): high-resolution schemes on a crystal-size axis

Growth moves crystals along a size axis, so a population balance needs a scheme for convection. The page rebuilds the error table of a published comparison of such schemes for a steady crystallizer, finds which cell face makes its largest entry, and shows what to do at that face.

- **Structures:** `S11` (population balance in the crystal size), `S5` (convective face flux, upwind against limited)
- **Reference:** R. Gunawan, I. Fusman and R. D. Braatz, AIChE J. 50(11), 2738-2749 (2004), doi `10.1002/aic.10228` (journal page = PDF page + 2737). LeVeque (2002), which the paper cites for its schemes, was not consulted.
- **Data:** Tables 5, 8 and 9 as printed (tier 2); Figs. 3a, 7 and 15, DIGITISED model curves of the paper (tier 4), for three comparisons only; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A crystallizer model must carry the crystal size distribution along a size axis without smearing it, and numerical schemes for this are compared by their error on test problems. For a steady crystallizer, Table 9 of Gunawan, Fusman and Braatz (2004) gives their high-resolution scheme an error over 200 <!-- claim: t9_factor_indep --> times smaller than that of the classical Lax-Wendroff scheme. **Rebuilt from the printed equations, that factor comes from one place, the face at zero size: with the zero density that the paper sets below zero size, the correction term of Lax-Wendroff lets extra crystals in there, almost as many as nucleation supplies, and the high-resolution scheme switches this term off.** With the term off at that face only, the summed error of Lax-Wendroff falls from 92 % <!-- claim: op_lw_open_indep --> of the crystals to 0.04 % <!-- claim: op_lw_closed_indep -->; with it on there, that of the high-resolution scheme rises from 0.4 % <!-- claim: op_hr_closed_indep --> to 87 % <!-- claim: op_hr_open_indep -->. So for this smooth distribution the gap between these two entries shows how each scheme treats the jump at zero size, not how accurately it carries crystals at larger sizes; for sharp distributions the high-resolution scheme is the more accurate one, as the paper shows.

This is Example 4 at 400 s and a Courant number of 0.0017 <!-- claim: courant -->. Lax-Wendroff adds to the upwind flux a correction term, proportional to the density difference across a cell face; a limiter reduces it where the distribution is not smooth (the paper's high-resolution scheme). The summed error adds absolute density error times cell width. The number of cells is deduced, not printed, and so is the use of densities at the cell centres (Eq. 3 of the paper defines cell averages): with them 1997 <!-- claim: c1_n_low --> to 2002 <!-- claim: c1_n_high --> cells return all six entries. The upwind error is numerical diffusion, as the paper says.

- **The paper reports these extra small crystals itself** (p. 2747, Fig. 11) and attributes them to numerical dispersion. In its Fig. 15 Lax-Wendroff near zero size is 1.9 <!-- claim: c19_low --> to 2.0 <!-- claim: c19_high --> times the steady state; we compute 1.94 <!-- claim: c19_steady -->.
- **No ranking the other way round:** the limiter also acts on the next face, which raises the high-resolution error.
- **Size-dependent growth:** the paper, citing LeVeque (2002), calls its scheme without limiter (Eq. 10) formally second order. We find this for the cell width at a small time step; with both refined together the order is one.
- Examples 1, 2, 3 and 5 are not reproduced.

For your own balance:

1. Put nuclei into the first cell; switch the correction term off at zero size.
2. Give a limiter the density `B0/G(0)` there, half a cell from the first centre (`G(0) > 0`).
3. Compare the number of crystals with nucleation minus outflow (`model.number_balance`; pass its `k` only for a run of `model.march`, otherwise keep the time step small against the residence time); then refine the grid, because smearing does not show there.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the printed schemes, the steady state of the unlimited scheme, the order and box tests, the pymrm balance `SizeBalance`, and `march` and `number_balance` for reuse), `test_model.py`, `data/` (the printed tables, the digitised curves and the check values, each with a provenance sidecar).
