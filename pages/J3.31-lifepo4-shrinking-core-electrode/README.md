# J3.31: Srinivasan and Newman (2004): a LiFePO4 electrode with a shrinking core, and what its moving front costs

Srinivasan and Newman (2004) model the discharge of a porous LiFePO4 electrode in which every particle has a lithium-rich shell that grows into a lithium-poor core. The page rebuilds the particle and the electrode from the paper, tests them on its digitised figures, and separates what the moving front costs from what the ohmic resistances cost.

- **Structures:** `S12` (front in every particle), `S8` (particles in an electrode), `S10` (potentials without a time derivative)
- **Reference:** V. Srinivasan and J. Newman, J. Electrochem. Soc. 151(10), A1517-A1529 (2004), doi `10.1149/1.1785012` (journal page = PDF page + 1515). The porous-electrode equations are cited by the paper, not printed; the page uses the forms of `J3.4`. The single group, the closed form and its correction are the page's own.
- **Data:** Figs. A1, A2, 4b, 5, 6, 7c and 8, DIGITISED (tier 4): model lines of the paper, plus measured points of Fig. 5; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**To get more charge out of this electrode at `2.6 mA/cm2`, start with the diffusion in the particles: at `2.5 V` a diffusivity `1000` times larger recovers 45.5 <!-- claim: c12_diffusion --> of the 46.7 <!-- claim: loss_26 --> mAh/g that the model loses, removing both ohmic resistances recovers 8.29 <!-- claim: c12_ohmic -->. In a particle the dimensionless current and the phase boundary act as one number, J = Istar/(1 - delta): at constant current it takes up 1 - (J/(1 + J))^3 of its charge, within 1.6% <!-- claim: c4_worst_0.9525 --> of the resolved moving front at the paper's boundary, `delta = 0.9525`. The pseudo-steady shell behind that formula, which the paper calls restrictive, changes the capacity of the whole electrode by at most 3.0 <!-- claim: c11_max --> of `156 mAh/g`, at the lowest of the six currents. At equal diffusivity the front reaches `80 %` of the charge only at a 14.4 <!-- claim: c6_ratio --> times smaller current than a solid solution. All electrode numbers need Table I's exchange current density in A/cm2, not A/m2, and its matrix conductivity corrected for porosity.**

- **Misprints and conflicts in the paper.**
  - Table I (p. A1521) prints the exchange current density `3.14 x 10^-6` with the unit A/m2. With that unit the discharge at `0.26 mA/cm2` starts at 2.995 <!-- claim: c9_plain --> V even without any ohmic resistance, against about `3.37 V` in Fig. 5. In A/cm2 the six lines of Fig. 5 end within 2.9 <!-- claim: c10_max --> mAh/g of the page. The reaction distribution of Fig. 6 does not support this: it fits the printed unit (rms 0.051 <!-- claim: fig6_printed -->) better than A/cm2 (0.111 <!-- claim: fig6_A -->), and half the value in A/cm2 best (0.019 <!-- claim: fig6_half -->, all in `1e-7 mol/(m2 s)`).
  - Fig. 6 (p. A1524) plots the flux with the sign opposite to Eq. 3.
- **What the paper does not print, scored as readings.** The matrix conductivity carries the factor `(1 - porosity)^1.5`: refitting the other two constants leaves 3.9 <!-- claim: refit_corrected --> mV rms with it and 15.1 <!-- claim: refit_uncorrected --> mV without. The exchange current density is not normalised at `50 %` state of charge, although the table's words point that way.
- **Where the page and the paper's figures differ.** The broken lines of Fig. A2 differ from the page by up to 0.071 <!-- claim: a2_dashed_09 --> (relative, `delta = 0.9`) and 0.194 <!-- claim: a2_dashed_0 --> (solid solution). The line of Fig. 7c with the larger diffusivity ends 4.1 <!-- claim: fig7_end --> mAh/g before the page's.
- **Limits.**
  - The ratio of the two recoveries is 5.49 <!-- claim: c12_ratio --> at `2.5 V` but 3.35 <!-- claim: ratio_2634 --> at `2.634 V`, where the paper's own line ends. They are separate experiments, not shares. At `6.5 mA/cm2` neither removal is enough.
  - The rule for the pseudo-steady shell was "less than 3 mAh/g"; the margin is small. It holds for the capacity of these six discharges, not for surface concentrations or other loads.
  - The planned rule for the order of the particle scheme was missed (orders 1.39 <!-- claim: c1_planned_10_20 --> and 1.80 <!-- claim: c1_planned_20_40 --> on 10 to 40 cells); after that run it was replaced by one on 40 to 80 cells, which holds (1.89 <!-- claim: c1_order_last -->).
  - Fig. 5 is a fit of six parameters, so agreement with it does not test the shrinking core, an arrangement that the paper itself calls unknown.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (three particle models, the electrode, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (ten digitised data sets and the check values, each with a provenance sidecar).
