# C1.8: Grabow and Mavrikakis (2011): 49 surface steps to methanol, and why 33 fits that agree do not fix the route

A mechanism of 49 surface steps for methanol on copper in a well-mixed reactor, with the 33 sets of energies that a later article fitted to measured rates. The page compares the route to methanol and the surface of the 33 sets, then holds the share of one route and fits the energies again.

- **Structures:** `S1`, `S10` (one well-mixed reactor in steady state, 22 surface balances, one site balance)
- **References:** L. C. Grabow and M. Mavrikakis, ACS Catal. 1(4), 365-384 (2011), doi `10.1021/cs200055d`; S. Rangarajan, C. T. Maravelias and M. Mavrikakis, J. Phys. Chem. C 121(46), 25847-25863 (2017), doi `10.1021/acs.jpcc.7b08089`; both with their Supporting Information. Rate law and conditions of G. H. Graaf et al. (1988) through pages `C2.4` and `C2.21`. P. Rubert-Nason et al., AIChE J. 60(4), 1336-1346 (2014), doi `10.1002/aic.14322`, for the fits before those of 2017.
- **Data:** printed tables, one DIGITISED figure, and 32 computed (not measured) sets of energies with a share held. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Methanol forms over copper from CO, CO2 and hydrogen; how much CO2 is used up follows from the water that forms with the methanol, but by which route the methanol forms does not. So Rangarajan, Maravelias and Mavrikakis (2017) fitted a mechanism of 49 surface steps to measured rates from 500 random starts, and printed the 33 best sets of energies. **All 33 give nearly the same answer: at an industrial condition 71 <!-- claim: c5_min --> to 83 <!-- claim: c5_max --> % of the methanol takes the CO2 route, through formate. The rates do not fix it that well: hold this share at 60 <!-- claim: t_60_route --> or at 90 <!-- claim: t_90_route --> %, fit the energies again, and the misfit to the measured rates rises by about a tenth, by our estimate; the authors accepted a fifth.** Restarting a fit shows how many valleys there are, not how wide they are.

- **The rise, by our estimate,** is 11.1 <!-- claim: c6_rise_60 --> and 8.3 <!-- claim: c6_rise_90 --> %: the squared distance to the rates of the authors' best set at 108 conditions of our choice, since the 75 runs are plotted without theirs. For three of the 33 sets the estimate is too high, up to 49 <!-- claim: est_worst --> % where the article has less than about `20 %`.
- **Range.** At the authors' `20 %` the share can be held from 57 <!-- claim: y20_low --> to 100 <!-- claim: y20_high --> %. Read as independent random error the same numbers leave 66 <!-- claim: y2_low --> to 79 <!-- claim: y2_high --> %, a test that also excludes 24 <!-- claim: n_excluded --> of the 33 sets.
- **Inside the runs** (`499.3 K`, `30 bar`) the 33 give 42 <!-- claim: c9_min --> to 67 <!-- claim: c9_max --> %; held, 33 <!-- claim: yt_low --> to 76 <!-- claim: yt_high --> %, by our estimate. The industrial condition is extrapolated.
- **The surfaces differ:** formate covers 0.0002 <!-- claim: c11_formate_min --> to 0.225 <!-- claim: c11_formate_max --> of the sites.
- **Three numbers.** In the best set the route share is 73.0 <!-- claim: t_259_route --> %, the CO2 used per methanol 69.3 <!-- claim: t_259_net --> % and the carbon that started as CO2 71.4 <!-- claim: t_259_label --> %.
- **Limits.** One printed flux is not met: 0.047 <!-- claim: c1_r25 --> against `0.038` 1/s. In the 2011 SI, Table 4, row R15 repeats R14 and rows R37 to R44 hold the numbers of R36 to R43; the page uses them so.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate constants, the reactors solved by `pymrm.newton`, the shares, the refit), `test_model.py`, `data/`.
