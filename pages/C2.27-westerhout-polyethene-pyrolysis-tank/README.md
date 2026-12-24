# C2.27: Westerhout et al. (1997): polyethene pyrolysis, and why the batch rate does not size a stirred tank

Westerhout et al. (1997) measured how fast molten polyethene and polypropene (`400` to `450 °C`) and polystyrene (`365` to `400 °C`) lose mass and fitted a model in which every bond of a chain breaks at random and short pieces evaporate. The page solves that model as a balance over chain lengths, in a batch and in a continuously fed stirred tank (the page's own case), and tests two short-cut ways to size the tank from the batch rate and one way that uses the whole batch curve.

- **Structures:** `S1`, `S11` (batch or single stirred tank; population balance in the chain length)
- **Reference:** R. W. J. Westerhout, J. Waanders, J. A. M. Kuipers and W. P. M. van Swaaij, Ind. Eng. Chem. Res. 36(6), 1955-1964 (1997), doi `10.1021/ie960501m` (journal page = PDF page + 1954). Second source: R. E. Harmon, G. SriBala, L. J. Broadbelt and A. K. Burnham, Energy & Fuels 35, 6765-6775 (2021), doi `10.1021/acs.energyfuels.1c00342`. Simha and Wall (1952) and the literature sets of Table 1 are cited through these papers, not consulted.
- **Data:** Tables 1, 4, 5 and 6 as printed (tier 2); points of the model curves of Figs. 9 and 11 and three markers of Fig. 1, DIGITISED (the data file also holds points of Figs. 6 and 10 that the page does not use); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**On the chain-breaking model that Westerhout et al. (1997) fitted to polyethene, a stirred tank sized with the batch rate at the wanted `95 %` conversion converts about half of the feed.** In this model the bonds of long carbon chains break at random places, and pieces that are short enough evaporate at once. For high-density polyethene at `430 °C` a well-mixed tank must hold 21 <!-- claim: r2_melt_min --> minutes of feed as melt; the batch rate at `95 %` gives 12 <!-- claim: r2_rate_min --> and a first-order law fitted at high conversion gives 14 <!-- claim: r2_first_min -->, because fresh long chains keep entering the tank and give little vapour when they break. On this model the whole batch curve does give the right size, without any chain constant: it is the area under the curve of melt left against time, each time weighted with the share of the feed that the melt outflow has not yet carried away. The missing share does not depend on the rate constant but the minutes do: matched to other published fits for high-density polyethene the model asks for up to about twice <!-- claim: r6_size7_t_ratio --> as much melt, and no measured tank was compared.

- **The two short cuts.** The first divides the conversion by the batch rate per amount of melt left, the second by a first-order constant fitted from `70` to `90 %`. Their tanks convert 47 % <!-- claim: r2_conv_rate --> and 53 % <!-- claim: r2_conv_first -->. Asked for `90 %`, the end of the fitted range, they convert 46 % <!-- claim: r2_conv_rate_90 --> and 49 % <!-- claim: r2_conv_first_90 -->.
- **The whole curve.** The weight is exp(-t/τ), where τ is the melt held over the melt outflow, here 6.9 <!-- claim: r2_tau_h --> h. With the melt over the feed as τ, the tank converts only 43 % <!-- claim: r2_conv_mean_stay -->.
- **When the curve fails.** If the rate depends on the conversion alone and is not first order, the batch-rate rule is exact and the area is wrong: 1.2 <!-- claim: r6_area_harmon_lo --> to 2.8 <!-- claim: r6_area_harmon_hi --> times the right melt for seven laws of Harmon et al., 0.20 <!-- claim: r6_area_power --> times for second order. One batch curve cannot tell the two cases apart.
- **The constant.** The chain model, matched to these seven fits by the time to `95 %`, asks for 21.1 <!-- claim: r6_size7_t_lo --> to 40.4 <!-- claim: r6_size7_t_hi --> min; another matching moves this range.
- **Limits.** The melt is mixed, all bonds are alike, and the evaporating length is printed for `430 °C` only. The paper sizes no reactor; both short cuts are the page's own.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, the chain-length balance with `pymrm.NumJac` and `pymrm.newton`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised points and the check values, each with a provenance sidecar).
