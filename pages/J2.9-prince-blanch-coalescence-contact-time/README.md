# J2.9: Prince and Blanch (1990): bubble coalescence and break-up rates, and the contact time behind them

Prince and Blanch (1990) build the coalescence rate of bubbles from three collision mechanisms (turbulence, buoyancy, laminar shear) times a film-drainage efficiency, and the break-up rate from collisions with turbulent eddies. The page rebuilds both rates from the printed equations, scores the steps the paper leaves open on the curves of its Fig. 1, and tests the printed mean radii with a steady population balance.

- **Structures:** `S11` (population balance in the bubble volume)
- **Reference:** M. J. Prince and H. W. Blanch, AIChE J. 36(10), 1485-1499 (1990), doi `10.1002/aic.690361004` (journal page = PDF page + 1484). The gas hold-up, which the paper does not print, comes from K. Akita and F. Yoshida (1973), doi `10.1021/i260045a015`, Eq. 11 (page `F1.1`). Kirkpatrick and Lockett (1974), Levich (1962), Oolman and Blanch (1986) and Chesters and Hofman (1982) are cited by the paper, not consulted. The closed form for the drainage with attraction, the class scheme and the fits are the page's own, verified on the page.
- **Data:** Figs. 1, 2 and 5 to 8 and the zero-salt points of Figs. 11, 12 and 14, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**With equal class numbers and one fitted scale, the printed break-up equations give seven of the eight nodes of Fig. 1 within a largest relative deviation of 0.045 <!-- claim: c2_dev_25 --> (water properties CHOSEN by the page); the first node, which lies on the axis, is left out. With that scale kept, Eq. 6 as printed and the baseline closure (c = 1: the paper's film thicknesses of p. 1488, the bubble radius as contact length and the equivalent radius that equals r for equal bubbles), the computed coalescence rate lies above the drawn one at every node, by a factor of at least 2.39 <!-- claim: lvl_smallest_100 --> over the three length rules and partner bubbles up to `0.15` to `0.31 cm³`; the smaller factors c tested give larger minimum ratios. The factor falls with the dissipation rate: at `1.10` times Eq. 6 the smallest is 1.36 <!-- claim: lvl_min_110 -->, and at 1.16 <!-- claim: lvl_eps_one_25 --> times Eq. 6 the smallest ratio reaches one.**

How large a factor c on the ratio of drainage to contact time would remove this depends on the sizes that take part, which the paper does not print. With equal numbers in the eight drawn classes and no larger partners, c = 1.69 <!-- claim: c6_min --> to 2.04 <!-- claim: c6_max --> fits the shape; with partners up to `0.25 cm³` it is 1.16 <!-- claim: wide_c_min --> to 1.61 <!-- claim: wide_c_max -->. The paper itself calls the length behind the contact time adjustable (p. 1488).

The printed mean radii do not decide. On the eight classes alone, at the hold-up of Akita and Yoshida, the printed ratio (c = 1) without shear gives 0.2396 <!-- claim: x8_r_44 --> and 0.2315 <!-- claim: x8_r_52 --> cm for the printed `0.24` and `0.23 cm`. With classes up to `1.2 cm³` the radii need c = 1.881 <!-- claim: c15_need_44 --> and 1.849 <!-- claim: c15_need_52 --> with shear, and without shear 1.31 <!-- claim: c15_none_44 --> and 1.27 <!-- claim: c15_none_52 -->. At the Akita and Yoshida hold-up and baseline dissipation, matching the mean volume of Fig. 2 without shear needs c = 1.55 <!-- claim: fig2_c_ay -->.

For the eight drawn classes the factor from the level is 1.985 <!-- claim: c7_harm -->. The level, the shape and the radii with shear give factors near 2 at the baseline dissipation. On increasing dissipation, the factor from the level leaves its CHOSEN window at 1.061 <!-- claim: flip_level_17 --> times Eq. 6. For the radii the first to leave is the factor for the upper rounding edge at `5.2 cm/s` (`0.235 cm`), at 1.059 <!-- claim: flip_c15_16 --> times; at `1.10` times Eq. 6 the printed radii themselves still need 1.65 <!-- claim: c15_110_44 --> (`4.4 cm/s`) and 1.62 <!-- claim: c15_110_52 --> (`5.2 cm/s`), inside the window `1.6` to `2.2`. The factor from the shape runs from 1.58 <!-- claim: c6_eps3_min --> to 2.14 <!-- claim: c6_eps3_max --> over the three length rules for `0.85` to `1.25` times Eq. 6.

The paper quotes contact times of "approximately 10 ms" (p. 1489) for turbulent dispersions, in its section on salt solutions and without a bubble size or a gas rate. Its Eq. 20 with the bubble radius gives a smallest value of 15.6 <!-- claim: c8_min --> ms over the class volumes of Fig. 1 and the gas rates of the study. This is no test of the curve for distilled water.

- **Misprints and conflicts in the paper.**
  - Eq. 19 (p. 1488) gives a quarter of the radius for two equal bubbles, while the text needs the radius itself. The page puts the factor 1/2 inside the bracket.
  - Two initial film thicknesses are printed: `1 x 10^-4 m` (p. 1488) and `10^-3 cm` (p. 1489).
  - The critical Weber number `2.3` (p. 1490) is on the bubble radius, while Eq. 27 defines it on the diameter, where the page finds 4.519 <!-- claim: c1_we_diameter_25 -->. Eq. 29 lacks the liquid density.
  - A `20 %` eddy is said to have "0.5%" of the energy of an eddy of the bubble size (p. 1489); Eq. 7 gives a fraction of 0.00274 <!-- claim: r0_energy_ratio -->.
  - Eq. 36 (p. 1493) carries a factor of liquid depth over port distance that the balance between the ports does not give.
- **A constant recomputed.** The `5.3` of Eq. 13 (p. 1487) holds for a transition point of 0.7055 <!-- claim: c18_alpha_low --> to 0.7150 <!-- claim: c18_alpha_high --> column radii, a range that includes the transition radius giving zero net flow across the column section. The paper says "approximately 0.7", and `0.7` itself gives 5.410 <!-- claim: c18_const_07 -->. This is no conflict.
- **Sensitivity to the lower eddy cutoff.** The paper calls eddies below `20 %` of the bubble size "unlikely to contribute significantly to the overall break-up rate" (p. 1489). Extending the page's Eq. 32 calculation from `20 %` down to `5 %` increases the predicted rate for the measured size distribution at `5.2 cm/s` by a fraction of 0.394 <!-- claim: c4_share_fig8 -->.
- **Laminar shear.** The paper says that shear collisions "become important at higher gas sparge rates when heterogeneous operation is achieved" (p. 1491). For the measured Fig. 8 size distribution, Eqs. 11 to 15 give shear a minimum share of 0.47 <!-- claim: c16_share_min --> of collisions across the five tested gas-rate/hold-up pairs at `4.4` and `5.2 cm/s` and hold-ups of `0.0997` to `0.163` (the paper prints no hold-up).
- **Fig. 7.** Its break-up points are computed in the paper from the coalescence data and the bubble sizes by the number balance of Eqs. 35 and 36 (pp. 1492-1493). They are not an independent measurement. The page compares the plotted rates with the port balance derived from Eqs. 35 and A5.
- **Film drainage with attraction has a closed form.** With the constant B that the paper uses in its numerical solutions (p. 1495), taken as a retarded term B/h^4 (Eq. 17 prints an unretarded term), it shortens the drainage to 0.849 <!-- claim: c11_min --> to 0.895 <!-- claim: c11_max --> of Eq. 18, so it cannot raise the ratio above the printed one.
- **Limits.** The largest partner bubble, the class numbers and the class range of the balance are CHOSEN. Two readings come close to the drawn curve in shape and level with the eight drawn classes (a film disk with the radius equal to the bubble diameter; a contact length of a quarter radius with the smaller film thickness); both are readings tested by the page, and it credits neither to the authors. The hold-up correlation is used for a column size its authors did not test. With c = 2 and the eight drawn classes the crossing of the two rates agrees with the figure within the CHOSEN limit for water at `25 °C` and misses it at `20 °C`; at the printed ratio (c = 1) and `25 °C` it lies at more than twice the drawn volume. Salt solutions are not modelled.

## Corrections

- 2026-12-27: said that the factor "from the radii leaves its window at" 1.059 times Eq. 6. That holds for the upper
  rounding edge of the radius at `5.2 cm/s` only.
- 2026-12-27: gave the agreement of the crossing of the two rates without its condition, c = 2.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kernels, the scores on Fig. 1, the class balance solved by `pymrm.newton`, the collocation, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
