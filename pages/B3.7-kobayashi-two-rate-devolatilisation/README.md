# B3.7: Kobayashi, Howard and Sarofim (1977): two competing rates of coal devolatilization, and what their data fix

Kobayashi, Howard and Sarofim (1977) measured the volatile yield of a lignite and a bituminous coal at `1000` to `2100 K` and described it with two competing first-order reactions, one with a low and one with a high yield (a model they credit to an earlier M.S. thesis). The page recovers the unprinted heating times from the drawn curves, rebuilds the curves, tests the scheme on the digitised yields, and asks what these data fix about the effect of the heating rate.

- **Structures:** `S1` (reactions along a temperature history), `S4` (transient radial conduction in the particle)
- **Reference:** H. Kobayashi, J. B. Howard and A. F. Sarofim, Symp. (Int.) Combust. 16(1), 411-425 (1977), doi `10.1016/S0082-0784(77)80341-X` (journal page = PDF page + 410). The two theses it cites for the scheme and for the flow model were not consulted.
- **Data:** Fig. 6, DIGITISED (tier 4): measured symbols and the authors' calculated curves; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The authors write that little effort went into a best fit and that their data give no adequate basis for a critical test of how the final yield depends on heating. In numbers:

**The six printed constants return all twelve calculated curves of Fig. 6 once one heating time per curve is read from them, and these times agree with the printed heating rates. With these histories, and alpha2 = `1`, refits of the competing scheme to the 127 <!-- claim: n_both --> digitised symbols of both coals lie closer to them than the printed set at each tested alpha1 from `0` to `0.5` (largest rms ratio 0.843 <!-- claim: c10_ratio_max -->, though none reaches the replicate scatter). Within this scheme the data fix the yield to `2100 K` at the fast end of the measured heating rates (0.570 <!-- claim: c11_fast_min --> to 0.593 <!-- claim: c11_fast_max --> at `1e5 K/s`), leave it open to about 0.099 <!-- claim: c11_mid_spread --> at their slow end, `1e4 K/s`, and wide open below them (0.217 <!-- claim: c11_slow_min --> to 0.501 <!-- claim: c11_slow_max --> at `1e3 K/s`, an extrapolation ten times below the lowest rate of the paper). Letting alpha2 drop to `0.65` as well fits the symbols about equally and widens the range at `1e5 K/s` to 0.549 <!-- claim: r6_other_fast_min --> to 0.593 <!-- claim: r6_other_fast_max -->. The consecutive scheme of the printed discussion, whose final yield does not depend on the heating rate, fits about as well (rms 0.877 <!-- claim: c12_ratio_both --> of the competing scheme for both coals, 0.798 <!-- claim: c12_ratio_lignite --> for the lignite, 1.018 <!-- claim: c12_ratio_bituminous --> for the bituminous coal).**

- **Curves.** The worst median residual of a rebuilt curve is 1.15 <!-- claim: c3_worst_median --> reading errors.
- **Two reactions against one, printed constants.** The rms of the pair is 0.762 <!-- claim: c9_ratio_both --> of that of the single reaction for both coals and 0.610 <!-- claim: c9_ratio_lignite --> for the lignite; for the bituminous coal it is a tie, 0.995 <!-- claim: c9_ratio_bituminous -->. This holds for the recovered histories; the page shows readings of the histories under which it reverses.
- **Per coal.** The bituminous coal prefers alpha1 = 0.41 <!-- claim: r5_best_bituminous -->. The lignite prefers a low alpha1: rms 0.0605 <!-- claim: r5_rms_lignite_0 --> at `0` against 0.0734 <!-- claim: r5_rms_lignite_3 --> at `0.3`. The value `0` is not a best estimate, because the first energy runs to its lower bound there: the lignite data do not determine it.
- **Fits on a bound.** 5 <!-- claim: r5_hits --> of the tabulated fits end on a bound of the first energy. Two are consecutive fits with heating times `1.3` times as long; with wider bounds their ratio to the competing scheme falls from 0.945 <!-- claim: c12_slow_both --> to 0.924 <!-- claim: c12_slow_wide_both --> (both coals) and from 1.054 <!-- claim: c12_slow_lignite --> to 0.978 <!-- claim: c12_slow_wide_lignite --> (lignite).
- **A test without histories.** 4 <!-- claim: c7_above --> of the digitised symbols lie more than `0.01` above the largest loss that any history up to the furnace temperature allows; the largest excess is 0.029 <!-- claim: c7_largest -->, less than the collection loss the paper reports.
- **The particle.** At `44 um` and `2100 K` the surface runs up to 342 <!-- claim: c16_lag_K --> K ahead of the centre (thermal diffusivity `1e-7 m2/s`, CHOSEN), yet the yield is that of an isothermal particle. It falls by `0.01` at a diameter of 108 <!-- claim: c17_size_um --> um.
- **Misprints in the paper.**
  - Eq. 6 (p. 422) lacks the minus sign in its exponent: as printed the loss at a constant `1510 K` is 1.54 <!-- claim: c2_printed_sign --> times the coal after `20 ms`.
  - The abstract (p. 411) gives "about 30% (d.a.f.) at 1260 K and 20ms"; the symbols of Fig. 6 come near that at about `190 ms`.
  - Fig. 6 (p. 422) draws a `1740 K` diamond at `7 ms` and a `1510 K` square at `46 ms` for the bituminous coal where Fig. 2 (p. 415) has `1000 K` triangles; kept as drawn.
- **Limits.** The temperature histories are not printed: the heating times are the page's reading of the drawn curves, not the authors' histories. The yields are digitised. The statement at `1e3 K/s` is an extrapolation. The completed yield is fixed inside the competing scheme, not across schemes. The thresholds of the verdicts were set with planning values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kinetics, the fits, the sphere solved with pymrm, the exact series, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and symbols and the check values, each with a provenance sidecar).
