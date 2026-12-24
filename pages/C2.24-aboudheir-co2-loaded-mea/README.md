# C2.24: The termolecular rate law for CO2 in loaded MEA, tested on two solutions with nearly equal free MEA (Aboudheir et al. 2003)

The page sets the rate law that Aboudheir et al. fitted to laminar-jet absorption of CO2 in loaded aqueous MEA against the measurements of the same paper, for two solutions with nearly the same free MEA that differ in total MEA and in CO2 content. A transient penetration model in pymrm shows what depletion of MEA at the interface contributes, and what the error of the law means for a packing height.

- **Structures:** `S4` (transient diffusion with reaction), `S10` (charge balance in the same system)
- **Reference:** A. Aboudheir, P. Tontiwachwuthikul, A. Chakma and R. Idem, Chem. Eng. Sci. 58, 5195-5210 (2003), doi `10.1016/j.ces.2003.08.014`. Properties of CO2 from the correlations reprinted by Jassim et al., Ind. Eng. Chem. Res. 46, 2823-2833 (2007), Eqs. 17 to 21. The thesis with the tabulated runs was not available.
- **Data:** Figs. 7, 8, 10, 12, 14 and 15, DIGITISED; Tables 2 to 5 as printed; two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Absorber design for washing CO2 out of flue gas with aqueous monoethanolamine (MEA) needs the reaction rate in solution that already holds CO2. Aboudheir et al. (2003) measured apparent rate constants (the rate per mole of dissolved CO2) at `293` to `333 K` and fitted one law in which only water and free MEA (neither bound to CO2 nor protonated) count. **Two of their solutions have nearly the same free MEA, `3 mol/dm³` MEA with little CO2 and `5 mol/dm³` with more; divided by the free MEA, the measured constant of the first is on average 1.39 <!-- claim: c4_mean --> times that of the second, where the law gives at most 1.15 <!-- claim: c4_law_max -->.** The law is up to 26 % <!-- claim: law_3M_most --> too low for the first and within 7 % <!-- claim: law_5M_most --> for the second; the authors print mean deviations up to `22 %` per temperature. The pair differs in total MEA and in CO2; in a second set of runs at these totals the error goes with total MEA. The cause is not established.

- **Limit of the law.** For equal densities the law gives at most 1.27 <!-- claim: c4_bound_max --> for this pair with any positive constants. The measured ratio is higher at 4 <!-- claim: c4_above --> of `5` temperatures; `293 K` is undecided.
- **Credit.** Fig. 8 and Table 3 of the paper show the difference; this page adds the comparison with the law and its limit.
- **Total MEA or CO2?** In the second set (Fig. 14) the law is too low in all 59 <!-- claim: c6_below --> runs. At similar loading (mol CO2 per mol MEA) it falls further short at `3` than at `5 mol/dm³` in 20 <!-- claim: one_total_n --> of 20 <!-- claim: one_total_of --> comparisons. At these totals a loading up to about `0.3` changes predicted over measured by at most 8 % <!-- claim: one_load_step -->; near `0.48` it is lower at both. At `7` and `9 mol/dm³` the pattern is not regular.
- **Depletion of MEA at the interface** can explain the average shortfall in Fig. 14 if the constants are uniform over the depth (the paper does not say), but not the difference within the pair at equal contact time.
- **For a column.** Total MEA is the same at both ends: never carry a correction from `3` to `5 mol/dm³`. At `7` and `9 mol/dm³` near loading `0.28` the two data sets correct the law in opposite directions: keep the larger height.
- **Limits.** Total MEA and loading are inferred; density, solubility, ion diffusivities and contact times are chosen.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (speciation, rate law, penetration model, closed forms, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a sidecar).
