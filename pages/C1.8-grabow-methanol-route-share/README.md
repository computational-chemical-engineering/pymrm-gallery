# C1.8: Grabow and Mavrikakis (2011): 49 surface steps to methanol, and how firmly the rates fix the route

A mechanism of 49 surface steps for methanol on copper in a well-mixed reactor, with the 33 sets of energies that a later article fitted to measured rates. The page compares the route to methanol and the surface of the 33 sets, then holds the share of one route and fits the energies again.

- **Structures:** `S1`, `S10` (one well-mixed reactor in steady state, 22 surface balances, one site balance)
- **References:** L. C. Grabow and M. Mavrikakis, ACS Catal. 1(4), 365-384 (2011), doi `10.1021/cs200055d`; S. Rangarajan, C. T. Maravelias and M. Mavrikakis, J. Phys. Chem. C 121(46), 25847-25863 (2017), doi `10.1021/acs.jpcc.7b08089`; both with their Supporting Information. Rate law and conditions of G. H. Graaf et al. (1988) through pages `C2.4` and `C2.21`. P. Rubert-Nason et al., AIChE J. 60(4), 1336-1346 (2014), doi `10.1002/aic.14322`, for the fits before those of 2017.
- **Data:** printed tables, one DIGITISED figure, and 32 computed (not measured) sets of energies with a share held. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Methanol forms over copper from CO, CO2 and hydrogen by two routes, and an analysis of the outlet gas does not show how much takes each. Rangarajan, Maravelias and Mavrikakis (2017) fitted a model of 49 surface steps to measured rates from many random starts, and printed their 33 best fits. **At an industrial condition all 33 send 71 <!-- claim: c5_min --> to 83 <!-- claim: c5_max --> % of the methanol through formate, the CO2 route. If a fit up to about `20 %` worse still counts as good, as in the article, the rates leave more room than that: fits forced to 60 <!-- claim: t_60_route --> or to 90 <!-- claim: t_90_route --> % are only about a tenth worse, by our estimate.** Fits that agree do not show how firmly the data fix a number; to see that, hold the number at another value and fit again.

- **How the rise is estimated.** The conditions of the measured runs are not printed. The estimate is the squared distance to the rates of the authors' best set, at 108 conditions of our choice. On 16 <!-- claim: syn_n --> fits to synthetic runs with a known answer it was up to 6.1 <!-- claim: syn_est_below --> points too low and up to 13.1 <!-- claim: syn_est_above --> too high; with 6.1 <!-- claim: syn_est_below --> added, the two forced fits are 17 <!-- claim: rise_60_up --> and 14 <!-- claim: rise_90_up --> % worse.
- **Range.** By both ways of counting the route, fits held at 60 <!-- claim: t_60_route --> and 95 <!-- claim: t_95_route --> % are 11.1 <!-- claim: c6_rise_60 --> and 12.7 <!-- claim: c6_rise_95 --> % worse. At a condition inside the runs (`499.3 K`, `30 bar`) fits with 40 <!-- claim: tl40_route --> and 75 <!-- claim: t75_route --> % are 13.7 <!-- claim: c10_rise_40 --> and 16.3 <!-- claim: c9_rise_75 --> % worse.
- **A stricter yardstick.** If the measuring errors are independent and random, a `95 %` test leaves only 64 <!-- claim: y63_low --> to 84 <!-- claim: y63_high --> %, by our estimate. That is close to the 71 <!-- claim: c5_min --> to 83 <!-- claim: c5_max --> % of the 33 fits: by that yardstick, their agreement does show about how firmly the rates fix the route. Free fits to eight sets of synthetic runs gave 66 <!-- claim: syn_free_min --> to 84 <!-- claim: syn_free_max --> % where the true share is 73 <!-- claim: t_259_route --> %.
- **The origin of the carbon** is another number: the share that comes from the CO2 of the feed can lie from 42 <!-- claim: c10_label_40 --> to 90 <!-- claim: c10_label_95 --> % in fits less than `20 %` worse.
- **The industrial condition** (`528 K`, `76 bar`) lies outside the runs, so the share there is extrapolated.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate constants, the reactors solved by `pymrm.newton`, the shares, the refit), `test_model.py`, `data/` (with `make_synthetic.py`, which makes the synthetic runs).
