# A2.10: Bezzo and Macchietto (2004): zone models from a flow field, their spread and the rate of a slow reaction

Zone (compartment) models replace a computed flow field by well-mixed zones with the flows between them. The page tests the printed results of Bezzo and Macchietto's mixing example against their own definitions, works out what the lost spread does to the rate of a slow second-order reaction, and runs the same checks on zone models of a two-dimensional flow chosen by the page, on which pymrm solves the tracer.

- **Structures:** `S1` (zones: ordinary equations in time), `S6` (tracer on a two-dimensional grid)
- **Reference:** F. Bezzo and S. Macchietto, Computers and Chemical Engineering 28, 513-525 (2004), doi `10.1016/j.compchemeng.2003.08.010` (journal page = PDF page + 512). Part I of the paper (Bezzo, Macchietto and Pantelides) was not consulted.
- **Data:** Tables 1 and 2 as printed (the paper's own model results); two sections of the tracer field, DIGITISED from Figs. 5 and 6 by one reader; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A zone model replaces a computed flow field by well-mixed zones, so it can mix the fluid more than the field does. Bezzo and Macchietto (2004) compare zone models of about a hundred zones with the field by the mean, the spread (standard deviation, third moment), the rms error and colour maps, and find zones drawn from the tracer best, which the printed standard deviations bear out. **By the printed means and standard deviations, the rate of a slow reaction between old and new fluid, proportional to the product of their fractions, is 31 <!-- claim: rate_t100_case1 --> and 47 <!-- claim: rate_t100_case2 --> % higher than in the computed field for the two sets of zones drawn from the dissipation rate, and 12 <!-- claim: rate_t100_case3 --> % higher for zones drawn from the tracer, `100 s` after the feed is switched (residence time `400 s`) and while little has reacted.** The printed rms errors do not fit these standard deviations: seven <!-- claim: t1_count --> of the nine are smaller than the difference of the two standard deviations, which the formula on p. 517 does not allow, and the cause is not established. So compare the standard deviations beside the error, as the paper does, and for such a reaction compare m(1 - m) - s² in both (m the volume-averaged tracer fraction, s its standard deviation).

- **Later.** At `300 s` the first two excesses are down to 5 <!-- claim: rate_t300_case1 --> and 7 <!-- claim: rate_t300_case2 --> %.
- **Support.** In the two drawn sections (`200 s` only) the standard deviations are at most 26 <!-- claim: sec_low_case_max --> % below the printed ones, but the rms differences are 3.4 <!-- claim: sec_factor_min --> to 5.1 <!-- claim: sec_factor_max --> times the printed errors.
- **Why the printed errors are so small is open.** Of the explanations tried, three remain: a missing constant factor, a missing square root, or an error taken over zone averages.
- **Dispersion between zones.** The paper's Eq. 5 has none. On a flow chosen by the page, with dispersion coefficient `0.02 m²/s`, adding it between zones of `0.2 m` lowers the rms error at `100 s` from 0.149 <!-- claim: cells_without_100 --> to 0.016 <!-- claim: cells_with_100 -->. With `0.004 m²/s` it raises the error of the same zones, because the flows between well-mixed zones already spread the tracer. This spreading shrinks with the zones: at `0.1 m` the error without dispersion is larger again, at 3 <!-- claim: refine_rises_small --> of 3 times.
- **Limits.** The velocity field and the zone network are not printed, so the paper's zone models cannot be rebuilt. Each reactant is in one of the two fluids only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (table and section tests, the chosen flow and its pymrm operators, the zoning algorithm, zone models, reaction, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised sections and the check values, each with a provenance sidecar).
