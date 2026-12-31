# C1.8: Grabow and Mavrikakis (2011): 49 surface steps to methanol, and how firmly the rates fix the route

A mechanism of 49 surface steps for methanol on copper in a well-mixed reactor, with the 33 sets of energies that a later article fitted to measured rates. The page compares the route to methanol and the surface of the 33 sets, then holds the share of one route and fits the energies again.

- **Structures:** `S1`, `S10` (one well-mixed reactor in steady state, 22 surface balances, one site balance)
- **References:** L. C. Grabow and M. Mavrikakis, ACS Catal. 1(4), 365-384 (2011), doi `10.1021/cs200055d`; S. Rangarajan, C. T. Maravelias and M. Mavrikakis, J. Phys. Chem. C 121(46), 25847-25863 (2017), doi `10.1021/acs.jpcc.7b08089`; both with their Supporting Information. Rate law and conditions of G. H. Graaf et al. (1988) through pages `C2.4` and `C2.21`. P. Rubert-Nason et al., AIChE J. 60(4), 1336-1346 (2014), doi `10.1002/aic.14322`, for the fits before those of 2017.
- **Data:** printed tables; DIGITISED curves of Figs. 8a and 9a (2011), Fig. 5 (2017) and, through page `C2.21`, Fig. 4 of Graaf et al.; and computed (not measured) sets of energies: 32 with a share held and 16 fits to synthetic runs. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

In the mechanism used here, methanol forms over copper from CO, CO2 and hydrogen by two routes, and an analysis of the outlet gas does not show how much takes each. Rangarajan, Maravelias and Mavrikakis (2017) fitted a model of 49 surface steps to measured rates from many random starts, and printed their 33 best fits. **At an industrial condition all 33 send 71 <!-- claim: c5_min --> to 83 <!-- claim: c5_max --> % of the methanol through formate, the CO2 route. How firmly the rates fix this share depends on how much worse a fit may be: by our estimate, fits forced to 60 <!-- claim: t_60_route --> or to 90 <!-- claim: t_90_route --> % are only about a tenth worse, which is within the article's limit for a good fit (about `20 %`) but not within a `95 %` test for independent random errors, which leaves about 64 <!-- claim: y63_low --> to 84 <!-- claim: y63_high --> %.** Fits that agree do not settle this by themselves: set the limit, hold the number elsewhere and fit again.

- **How "worse" is estimated.** Not all conditions of the 75 runs are printed, so we take the squared distance to the rates of the authors' best fit, at 108 chosen conditions. On 16 <!-- claim: syn_n --> fits to synthetic runs, where the rise can be computed directly, this was up to 6.1 <!-- claim: syn_est_below --> points too low and up to 13.1 <!-- claim: syn_est_above --> too high. With 6.1 <!-- claim: syn_est_below --> added, the fits forced to 60 and 90 % are 17 <!-- claim: rise_60_up --> and 14 <!-- claim: rise_90_up --> % worse.
- **Which share.** We count all steps by which carbon leaves formate or formic acid. By the narrower path that the article names, set 483 has 2 <!-- claim: rb_483 --> %.
- **The `95 %` test.** Its limit, a rise of 4.5 <!-- claim: rnd_63 --> %, is smaller than the error of our estimate, so the range is rough. Free fits to eight synthetic draws (few) gave 66 <!-- claim: syn_free_min --> to 84 <!-- claim: syn_free_max --> % where the true share is 73 <!-- claim: t_259_route --> %. The 33 fits span about as much, but not all of them lie within this limit (about `20` by the article's Fig. 5, DIGITISED, and 9 <!-- claim: n_within --> by our estimate), so their span does not measure it.
- **The origin of the carbon** is another number: in fits less than `20 %` worse by our estimate, before the 6.1 <!-- claim: syn_est_below --> points are added, 42 <!-- claim: c10_label_40 --> to 90 <!-- claim: c10_label_95 --> % of it comes from the CO2 of the feed.
- **The industrial condition** (`528 K`, `76 bar`) lies outside the runs: the share is extrapolated. At a test condition inside the runs (`499 K`, `30 bar`) the 33 sets give 42 <!-- claim: c9_min --> to 67 <!-- claim: c9_max --> %.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate constants, the reactors solved by `pymrm.newton`, the shares, the refit), `test_model.py`, `data/` (with `make_synthetic.py`, which makes the synthetic runs).
