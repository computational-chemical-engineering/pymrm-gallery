# J3.48: MSMR open-circuit potential (Verbrugge et al. 2017): what one diffusion coefficient looks like in a potential-step experiment

Verbrugge et al. (2017) write the open-circuit potential of an insertion electrode as a sum of galleries with a printed parameter table, and derive the chemical-potential gradient that a diffusion equation needs. The page rebuilds the model from the table and solves potential steps on a sphere of Table I graphite with pymrm for one constant lithium-vacancy coefficient D0: what diffusivity does an experimenter read, and what returns the constant?

- **Structures:** `S4` (transient diffusion in a sphere)
- **Reference:** M. Verbrugge, D. Baker, B. Koch, X. Xiao and W. Gu, J. Electrochem. Soc. 164(11), E3243-E3253 (2017), doi `10.1149/2.0341708jes` (journal page = PDF page + 3241). Baker and Verbrugge (2012) and (2018) are cited, not consulted.
- **Data:** Table I (tier 2); Figs. 1, 3 and 10, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**With Table I graphite at `298 K`, zero stress and one constant lithium-vacancy coefficient D0 (Eq. 29), the Fick diffusivity varies by a factor of 70.8 <!-- claim: chi_span --> between `0.05` and `0.25 V`: the printed isotherm rewritten, not a measurement. A simulated `10 mV` potential step on a sphere with its surface at equilibrium, read at half uptake, reports a mean of that factor weighted towards the surface composition, so a step and its reverse disagree by up to a factor of 2.85 <!-- claim: ratio_most -->. Dividing a single step by the mean weighted in proportion to the distance from the starting composition returns D0 within `5 %` at every step of four staircases (0.96 <!-- claim: one_min --> to 1.03 <!-- claim: one_max -->); a long-time slope is not corrected this way. The spread and the asymmetry do not show that D0 is constant: a slow surface reaction without any diffusion resistance gives a raw spread of 124 <!-- claim: rival_span_min --> or more and a largest direction ratio of 2.38 <!-- claim: rival_ratio_least --> or more on each of the four staircases. What supports a constant D0 is a corrected value that stays the same over all steps.**

- **Two conventions for the width parameter.** Eq. 3, Eqs. 9 to 12 and Table I agree with each other: a small omega is a flat plateau. Fig. 1 (p. E3245) and the Appendix (p. E3253) use the reciprocal: the digitised lines of Fig. 1 lie within 1.75 <!-- claim: fig1_reciprocal_mV --> mV of Eq. 3 with 1/omega and as far as 271 <!-- claim: fig1_eq3_mV --> mV from Eq. 3 as printed.
- **Other places that differ from Table I or Eq. 29.**
  - Iron phosphate (p. E3250): "on the order of 1 mV" between x = `0.1` and `0.9`; Table I gives 9.73 <!-- claim: lfp_plateau_mV --> mV, and the curves drawn in Fig. 10 agree with that size.
  - NMC622 (p. E3252): omega is said to be at least 1 for all four galleries; Table I prints 0.96710 <!-- claim: nmc_omega1 --> for the first. Its parameters give an occupancy of 0.1274 <!-- claim: nmc_x_43 --> at `4.3 V`, where `0.1325` is printed.
  - Eq. 26 does not define the chemical potential for which Eqs. 28 and 29 (p. E3247) hold; the page uses Eqs. 27 to 29 only.
  - Slips: a missing differential above Eq. 21 (p. E3246), "Figure 1" for Fig. 3 in the caption of Fig. 4 (p. E3248), a missing Fe on p. E3250.
- **Which coefficient is constant matters.** The factor 71 belongs to the lithium-vacancy coefficient. A constant component diffusivity gives a span of 452 <!-- claim: component_span -->, equal hops inside each gallery 33.1 <!-- claim: gallery_span -->. These are other choices, not errors, and each passes its own recovery test.
- **Limits.** The weight was chosen after a scan and belongs to the half-uptake reading. At `20 mV` one corrected step gives 0.89 <!-- claim: one_20mV_min --> to 1.05 <!-- claim: one_20mV_max -->. The low end of the factor, 0.121 <!-- claim: chi_min -->, is a property of a fit to filtered data. Between `0.145` and `0.205 V` the measured derivative (DIGITISED) is 0.71 <!-- claim: dxdU_shoulder_min --> to 1.52 <!-- claim: dxdU_shoulder_max --> times that of Table I, so the `5 %` does not hold for a measured electrode described by this table. No measured diffusivity is compared.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the isotherm, the means, the sphere solved by pymrm, the surface-reaction case, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Table I, four digitised files and the check values, each with a provenance sidecar).
