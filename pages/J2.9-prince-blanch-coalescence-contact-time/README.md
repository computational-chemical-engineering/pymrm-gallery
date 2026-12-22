# J2.9: Prince and Blanch (1990): bubble coalescence and break-up rates, and the contact time behind them

Prince and Blanch (1990) build the coalescence rate of bubbles from three collision mechanisms (turbulence, buoyancy, laminar shear) times a film-drainage efficiency, and the break-up rate from collisions with turbulent eddies. The page rebuilds both rates from the printed equations, scores the steps the paper leaves open on the curves of its Fig. 1, and tests the printed mean radii with a steady population balance.

- **Structures:** `S11` (population balance in the bubble volume)
- **Reference:** M. J. Prince and H. W. Blanch, AIChE J. 36(10), 1485-1499 (1990), doi `10.1002/aic.690361004` (journal page = PDF page + 1484). The gas hold-up, which the paper does not print, comes from K. Akita and F. Yoshida (1973), doi `10.1021/i260045a015`, Eq. 11 (page `F1.1`). Kirkpatrick and Lockett (1974), Levich (1962), Oolman and Blanch (1986) and Chesters and Hofman (1982) are cited by the paper, not consulted. The closed form for the drainage with attraction, the class scheme and the fits are the page's own, verified on the page.
- **Data:** Figs. 1, 2 and 5 to 8 and the zero-salt points of Figs. 11, 12 and 14, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The break-up curve of Fig. 1 follows from the printed equations with one free scale: the largest deviation on seven nodes is 0.045 <!-- claim: c2_dev_25 --> with water properties CHOSEN by the page. The shape of the coalescence curve does not follow. It needs a ratio of drainage time to contact time of 1.69 <!-- claim: c6_min --> to 2.04 <!-- claim: c6_max --> times the largest value that the printed film thicknesses and the bubble radius give; at that largest printed value the deviation is 0.252 <!-- claim: r2_dev_1 -->, at twice it 0.040 <!-- claim: r2_dev_2 -->. The paper itself says that the length in the contact time "may be considered to be an adjustable variable" (p. 1488), so this is the size of that parameter behind the drawn curve, not a contradiction. The paper quotes contact times of "approximately 10 ms" (p. 1489), while its Eq. 20 with the bubble radius gives a smallest value of 15.6 <!-- claim: c8_min --> ms over its bubble classes and gas rates. The level of the curve gives the same factor, 1.985 <!-- claim: c7_harm -->, and so do the printed mean radii with laminar shear, 1.881 <!-- claim: c15_need_44 --> and 1.849 <!-- claim: c15_need_52 -->, at the hold-up of Akita and Yoshida. That support holds only for the dissipation rate of Eq. 6 as printed: the factor from the level falls to `1.5` at 1.101 <!-- claim: flip_level_15 --> times Eq. 6, while the factor from the shape runs from 1.91 <!-- claim: c6_eps_min --> to 2.14 <!-- claim: c6_eps_max --> for `0.85` to `1.25` times Eq. 6.**

- **Misprints and conflicts in the paper.**
  - Eq. 19 (p. 1488) gives a quarter of the radius for two equal bubbles, while the text needs the radius itself. The page puts the factor 1/2 inside the bracket.
  - Two initial film thicknesses are printed: `1 x 10^-4 m` (p. 1488) and `10^-3 cm` (p. 1489).
  - The critical Weber number `2.3` (p. 1490) is on the bubble radius, while Eq. 27 defines it on the diameter, where the page finds 4.519 <!-- claim: c1_we_diameter_25 -->. Eq. 29 lacks the liquid density.
  - The constant `5.3` of Eq. 13 (p. 1487) needs a transition point of 0.7055 <!-- claim: c18_alpha_low --> to 0.7150 <!-- claim: c18_alpha_high --> column radii; the printed `0.7` gives 5.410 <!-- claim: c18_const_07 -->.
  - A `20 %` eddy is said to have "0.5%" of the energy of an eddy of the bubble size (p. 1489); Eq. 7 gives a fraction of 0.00274 <!-- claim: r0_energy_ratio -->.
  - Eq. 36 (p. 1493) carries a factor of liquid depth over port distance that the balance between the ports does not give.
- **Two statements of the paper that its own equations do not support.** Eddies below `20 %` of the bubble size add a fraction 0.394 <!-- claim: c4_share_fig8 --> to the break-up rate of the measured size distribution at `5.2 cm/s`. Laminar shear by Eqs. 11 to 15 has a smallest share of 0.47 <!-- claim: c16_share_min --> in all collisions at `4.4` and `5.2 cm/s`.
- **Film drainage with attraction has a closed form.** With the printed constant B it shortens the drainage to 0.849 <!-- claim: c11_min --> to 0.895 <!-- claim: c11_max --> of Eq. 18, so it cannot supply the factor.
- **Limits.** Two readings coincide with the drawn curve (a film disk with the radius equal to the bubble diameter; a contact length of a quarter radius with the smaller film thickness), and the page credits neither to the authors. The hold-up correlation is used for a column size its authors did not test. The crossing of the two rates agrees with the figure within the CHOSEN limit for water at `25 °C` and misses it at `20 °C`. Salt solutions are not modelled.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kernels, the scores on Fig. 1, the class balance solved by `pymrm.newton`, the collocation, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
