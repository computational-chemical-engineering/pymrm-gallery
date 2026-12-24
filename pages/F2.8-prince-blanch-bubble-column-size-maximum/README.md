# F2.8: Prince and Blanch (1990): higher up their bubble column the largest bubbles came at a lower gas rate

Prince and Blanch (1990) measured the mean bubble volume at two heights of a bubble column at eight gas rates, and computed bubble sizes at the equilibrium between coalescence and break-up. The page carries the same two rate laws up the column, as one population balance in height and bubble size, and compares the maximum of the size at the two heights.

- **Structures:** `S2` (marching in height), `S3` (boundary-value problem with gas dispersion), `S11` (population balance in the bubble volume)
- **Reference:** M. J. Prince and H. W. Blanch, AIChE J. 36(10), 1485-1499 (1990), doi `10.1002/aic.690361004` (journal page = PDF page + 1484). Gas hold-up: K. Akita and F. Yoshida (1973), doi `10.1021/i260045a015`, Eq. 11 (page `F1.1`). Second break-up law: H. Luo and H. F. Svendsen (1996), doi `10.1002/aic.690420505`, Eq. 27 (page `J2.8`). Dispersion scale: W.-D. Deckwer, R. Burckhart and G. Zoll (1974), doi `10.1016/0009-2509(74)80025-4`, Eq. 1 (page `F2.1`). Background: K. Akita and F. Yoshida (1974), doi `10.1021/i260049a016`, pp. 86 and 87.
- **Data:** Fig. 6 and one point of Fig. 5, DIGITISED on page `J2.9` (tier 4) and loaded from there, as is Fig. 8; the zero-salt point of Fig. 13, digitised for this page; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the bubble column of Prince and Blanch (1990) the largest bubbles came at a lower gas rate higher up: at about 1.75 <!-- claim: c2b_rate_upper --> cm/s at `1.8 m` above the spargers, against about 3.5 <!-- claim: c2b_rate_lower --> cm/s at `0.8 m` (eight gas rates, read from their Fig. 6; the paper does not comment on the shift).** The authors state that the bubble size had reached equilibrium between coalescence and break-up only at their two highest gas rates. Their own laws for the two processes, carried up from the sizes measured at `0.8 m`, shift the maximum the same way; at equilibrium these laws give no maximum between `0.58` and `3.5 cm/s`, the mean bubble volume only falls as the gas rate rises. So in these laws the maximum is there because the rise is too short to reach equilibrium; for the experiment the cause is not established. The sizes are not predicted: they move with the gas hold-up, which was measured but is not printed, and with the contact time of two bubbles, for which the paper gives an order of magnitude only.

With the gas hold-up of Akita and Yoshida (1973), Eq. 11, the computed maximum lies at about 1.9 <!-- claim: c4_max_1m --> cm/s after `1 m` of rise and at about 1 <!-- claim: c4_max_4m --> cm/s after `4 m`. Over the contact times, hold-ups and dissipation rates tried it lies at 1.25 <!-- claim: c3_peak_min_1m --> to 2.46 <!-- claim: c3_peak_max_1m --> cm/s after `1 m`. In these cases the computed volume at the lowest gas rate and `1.8 m` is at most a quarter of the equilibrium volume.

- **The data.** From `1.75` to `3.5 cm/s` the volume changes by a factor 1.209 <!-- claim: c2b_lower --> at `0.8 m` and 0.827 <!-- claim: c2b_upper --> at `1.8 m`. This is outside the reading error, not far above the 1.14 <!-- claim: r1_fig13 --> between two values at the same gas rate.
- **What the laws miss.** The measured growth between the two heights falls with gas rate, from a factor 2.22 <!-- claim: r1_growth_first -->; the computed growth has an inner maximum.
- **Another break-up law.** With the law of Luo and Svendsen (1996), the hold-up of Eq. 11 and contact-time factors of one to three, the maximum lies at 1.0 <!-- claim: c9_min_1m --> to 1.2 <!-- claim: c9_max_1m --> cm/s after `1 m`, and the equilibrium volume still falls, by a factor of 2.2 <!-- claim: c9_fall_min --> to 3.1 <!-- claim: c9_fall_max -->. This is not so for every hold-up law: with the hold-up from $U = 25\phi(1-\phi)^{1.4}$ and a contact-time factor of one the equilibrium volume rises again at the highest of the six gas rates.
- **Limits.** The lowest gas rate lies below the runs with water and air behind Eq. 11. The size distribution at the lower port is CHOSEN. Statements on shape stop at `3.5 cm/s`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the rate laws, the balance on fixed pivots, the pymrm column, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the zero-salt point and the check values, each with a provenance sidecar).
