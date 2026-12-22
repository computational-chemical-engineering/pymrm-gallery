# A3.13: Zehner and Schlünder's bed conductivity against its own unit cell

The Zehner-Schlünder formula for the stagnant conductivity of a packed bed comes with a unit cell that Kandula (2010) prints. The page derives the formula from the printed cell, solves heat conduction in the same cell with pymrm, compares both with the printed rows of Mou et al. (2025), and computes what a contact area and the rarefied gas in the narrow gap would do.

- **Structures:** `S6` (steady conduction on an `(r, z)` grid)
- **Reference:** P. Zehner and E. U. Schlünder, Chem. Ing. Tech. 42, 933-941 (1970), doi `10.1002/cite.330421408`, not consulted. Read from M. Kandula, NASA KSC-2010-007 (2010), Eqs. 8 to 10 (the cell and the formula), and X. Mou, W. Zhou, Z. Bao and W. Huang, Powder Technol. 453, 120604 (2025), doi `10.1016/j.powtec.2024.120604` (contact term, gas correction, tables). The strip derivation, the bounds, the growth law, the contact disc, the local gap and the solution of the cell are the page's own.
- **Data:** Tables 1, 2 and 3 of Mou et al., typed from the page images (tier 2; the measurements are those of five earlier papers, read second hand); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The formula is its unit cell with sideways conduction forbidden, a lower bound. At porosity `0.40` the resolved cell conducts 1.167 <!-- claim: c7_ratio_k10 --> times the formula at a conductivity ratio of `10`, 1.445 <!-- claim: c7_ratio_k100 --> times at `100` and 1.645 <!-- claim: c7_ratio_k1000 --> times at `1000`. With the same uniform gas conductivity it lies above the measurement on all 39 <!-- claim: c10_rows_above --> printed rows, by a fraction of 0.208 <!-- claim: c10_excess_min --> to 0.787 <!-- claim: c10_excess_max -->, while the formula with the contact term of Mou et al. follows those rows with a mean absolute error of 0.0628 <!-- claim: c9_mape_all -->. So this agreement does not show that heat flows in the cell as the formula assumes. The difference must be made up elsewhere, for example by a neglected resistance in the narrow gap or by contacts rounder than the cell's.**

- **One candidate.** With the local gap width in the gas correction (the page's reading; Mou et al. use the particle size), a gas jump length of 0.00683 <!-- claim: c12_jump_k100 --> particle diameters at a ratio of `100`, or 0.00102 <!-- claim: c12_jump_k1000 --> at `1000`, brings the resolved cell down to the formula at porosity `0.40`. For the six rows of LaNi4.7Al0.3 every input is printed or recovered. With Eqs. 3 to 5 of Mou et al., the formula weight as $M_s$ and the local gap as the length, the cell lies 14.5 % <!-- claim: c20_gap_low --> to 48.3 % <!-- claim: c20_gap_high --> below the measurement. Taken alone, this candidate has the right sign and is too large there. The page does not claim that it is the cause.
- **The contact fraction does not carry over to a resolved cell.** In Eq. 7 of Mou et al. it is the area share of a straight solid column. At porosity `0.40` a contact disc of that share (`1.7e-3`) adds 3.8 <!-- claim: c11_gain_k100 --> (ratio `100`) to 19.6 <!-- claim: c11_gain_k1000 --> (ratio `1000`) times what the contact term of the formula adds.
- **Pressure.** On the data of Hahne and Kallweit in Table 2 the corrected formula has 0.143 <!-- claim: c14_rise_min --> to 0.276 <!-- claim: c14_rise_max --> of the measured rise with pressure. The authors' own powders are printed as figures and cannot be tested.
- **Misprints.** 2 <!-- claim: c16_outside --> of the 162 <!-- claim: c16_cells --> printed relative errors do not fit their row (Table 3 of Mou et al.): SS 304 at `400 °C`, where the prediction `0.278` does not give the printed error of `5 %` (`0.378` would), and the Yagi-Kunii error of LaNi5 at porosity `0.669`. No result uses either.
- **For pymrm users.** Where the interface cuts cells, the harmonic mean of two cell-centre conductivities converges at order 0.90 <!-- claim: c18_order_k1000 --> only; the series resistance of the segment between the centres, with faces on the interface, restores second order.
- **Limits.** The gas conductivity is not printed. It is recovered from the printed predictions, so for the formula the comparison is an identity with the printed column; for the resolved cell it is not. No radiation, no flow, conductivity ratios of at least `1`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the formula, the `UnitCell` solver, the finite-element bracket and the functions for the printed rows), `test_model.py`, `data/` (three tables and the check values, each with a provenance sidecar).
