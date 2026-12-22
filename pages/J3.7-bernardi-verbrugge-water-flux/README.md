# J3.7: Bernardi and Verbrugge (1992): fuel-cell water flux and the thickness of the catalyst layers

In a fuel cell with a saturated membrane, protons drag water to the cathode and a higher cathode pressure pushes it back. Bernardi and Verbrugge model membrane, two catalyst layers and two gas diffusers, and give an explicit formula for the water velocity (Eq. A-11) that treats the catalyst layers as interfaces. The page solves the printed model with its layers on one pymrm grid and measures what that treatment does to the range of current that needs no external water.

- **Structures:** `S3` (steady boundary value problem on a layered domain), `S10` (pressure and potential fixed by constraints on the fluxes)
- **Reference:** D. M. Bernardi and M. W. Verbrugge, J. Electrochem. Soc. 139(9), 2477-2491 (1992), doi `10.1149/1.2221251` (journal page = PDF page + 2475). The half cell of the same authors, AIChE J. 37(8), 1151-1163 (1991), doi `10.1002/aic.690370805`, is used for one comparison. Ticianelli et al. (1988) and Verbrugge and Hill (1990) are cited by the paper, not consulted. The closed form with layers, the gas moments, the equivalent thickness and the sum for the cell potential are the page's own, verified on the page.
- **Data:** Figs. 3, 4, 8 and 9, DIGITISED (tier 6): model curves of the paper, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the printed model at its base case, one of the two assumptions behind Eq. A-11 is minor and the other is not. The cathode vapour flux varies by a fraction 0.0069 <!-- claim: c15_variation -->, within the printed "less than 1%". But each `10 µm` catalyst layer holds `40 %` membrane, so for water and current it counts as `25 µm` of membrane, against `230 µm` for the membrane itself. With its layers, the model moves the upper end of the current range that needs no external water from 564.4 <!-- claim: edge_a11_hi --> to 417.2 <!-- claim: edge_full_hi --> mA/cm² and the lower end from 193.4 <!-- claim: edge_a11_lo --> to 166.1 <!-- claim: edge_full_lo --> mA/cm² (the paper prints "approximately 150 and 550"). The nine levels drawn in Fig. 9 coincide with the formula (rms 0.043 <!-- claim: c2_rms -->, in `1e-5 cm/s`), not with the full equations (0.898 <!-- claim: read_full -->). The water flux of the full model does not depend on the kinetics while both gases are used up inside their layers (checked from `0.05` to `1 A/cm²`). With the two layers added to the membrane as equivalent thickness, the formula gives the three reversal currents of the full model to a fraction 0.0040 <!-- claim: c11_worst -->.**

- **Misprints in the paper.**
  - Eq. A-11 (p. 2489): the term with the cathode vapour flux and the water made needs a minus sign, from Eqs. A-6 and A-8. As printed, the formula misses Fig. 9 by 2.870 <!-- claim: read_printed --> rms, in `1e-5 cm/s`. Eq. A-10 has a plus where Eq. 10 gives a minus.
  - Eq. A-1 (p. 2489): the sign of the nitrogen term is opposite to Eq. 5.
  - Eq. 11 (p. 2480): the right side lacks the porosities that the sentence before it prints.
  - Footnote f (p. 2486): vapour absorption at the cathode is given as "<0.004" water molecules per proton; Eq. 5 gives 0.0268 <!-- claim: t_vapour_c -->.
- **What rests on what.** The range depends on the membrane permeability, which the authors fitted, and on their printed porosity correction of the layers. If the transport coefficients of the layers fell as the porosity to the power `1.5`, the range would be 152.6 <!-- claim: bruggeman_lo --> to 360.3 <!-- claim: bruggeman_hi --> mA/cm². Rounding of the printed inputs cannot remove the effect: at equal rounding the smallest shift of the lower end is a fraction -0.120 <!-- claim: c7_largest_lo -->.
- **When the assumption is minor.** An end of the range moves by `10 %` (CHOSEN threshold) when each layer is worth 16.42 <!-- claim: r4_thickness_lo --> µm of membrane (lower end) or 7.76 <!-- claim: r4_thickness_hi --> µm (upper end).
- **Limits.** The page does not say how the authors computed their figures. The cell potential is the page's own sum, because the paper prints no equation for it; it differs from the model line of Fig. 3 by 0.0155 <!-- claim: c16_rms --> V rms, and the cathode band of Fig. 4 is smaller than the page's cathode overpotential, for a reason the page does not know. Base case only; the range is a property of the printed model, not a prediction for a real cell.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`FuelCell` on pymrm operators, the closed forms, and the studies as functions that the break table reruns with a defect), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
