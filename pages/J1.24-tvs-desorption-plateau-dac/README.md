# J1.24: Wurzbacher et al. (2016): why the middle of a humid bed stays at 42 °C during vacuum desorption

Wurzbacher, Gebald, Brunner and Steinfeld (2016) heated a square bed of a CO2 sorbent, which had taken up CO2 and water from humid air, from its walls under vacuum and modelled it in two dimensions. The page rebuilds the model from the printed equations and asks at which temperature the middle stands still, and why there.

- **Structures:** `S4`, `S6`, `S10` (a transient in two space directions; isotherms that couple all fields; an outflow fixed by the constant pressure)
- **Reference:** J. A. Wurzbacher, C. Gebald, S. Brunner and A. Steinfeld, Chem. Eng. J. 283, 1329-1338 (2016), doi `10.1016/j.cej.2015.08.035`, with its supporting information. Of the thesis of J. A. Wurzbacher (Diss. ETH No. 22172, 2015, doi `10.3929/ethz-a-010432423`) pages 15, 16, 38, 39, 43, 44, 62, 74, 86, 87, 94, 100, 107, 120 and 121 were read (pages 15, 16, 38 and 39: another sorbent, and the temperature of its middle at five pressures).
- **Data:** wall temperature (Fig. 2), crossing times (Fig. S7) and four desorption times (thesis, Fig. 5-26), all DIGITISED (tier 4); the measured centre curve is loaded from `J1.15`; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the run of Wurzbacher et al. (2016) a `72 mm` square bed of a porous sorbent, loaded with CO2 and water from humid air at `20 °C`, was pumped down to `62 mbar` and heated from its walls: its middle warmed within minutes and then stood still between `41` and `43 °C` for about half an hour.** The authors measured and modelled this, and explain it by water that the cold middle first takes up and later gives off. The page adds why it stops there: the uptake warms the sorbent until it is in equilibrium with vapour at the pump pressure, and a heat balance by hand puts that temperature `1` to `2 °C` above the measured one. In the model the pump pressure and the loading air set the temperature at which the standstill starts; at the conditions of that run a hotter wall, a narrower bed or a better conductor hardly changes it, but ends the standstill sooner. That end is not the end of the desorption: in the model about a third <!-- claim: c20_released --> of the CO2 that the run releases is then still in the bed.

- **Who says what.** The authors find the level "precisely predicted" by their model (p. 1335). On another sorbent the thesis measured that the middle stops warming fast at a temperature that rises with the pump pressure (Fig. 3-11). The page adds the hand value: 42.9 <!-- claim: c3_level --> °C, against a top of 42.45 <!-- claim: c1_level --> °C in the model and 41.2 <!-- claim: c6_low --> to 41.8 <!-- claim: c6_high --> °C measured.
- **Range.** In nine modelled cases (`25`, `62` and `100 mbar`; `40`, `58.3` and `80 %` humidity; loaded at `20 °C`) the hand value lies 0.43 <!-- claim: c2_min --> to 1.11 <!-- claim: c2_max --> K above the start of the standstill (1 % air left in the middle). Loaded at `10 °C` it is 1.5 <!-- claim: c15_cold_min --> to 2.0 <!-- claim: c15_cold_max --> K at `62 mbar` and 3.9 <!-- claim: c15_cold_100 --> K at `100 mbar`. At `100 mbar`, `40 %` humidity and a wall of `60 °C` nothing stands still: the middle passes the hand value after 56 <!-- claim: c19_pass --> min.
- **One test.** The one measured curve used stays between `41` and `43 °C` for 29 <!-- claim: c6_band --> min, the model 38 <!-- claim: c1_band --> min, cause not established.
- **Diffusion.** The gap between two curves of Fig. S7 comes back to 0.09 <!-- claim: c7_density --> min with the printed flux (gradient of the density), to 1.5 <!-- claim: c7_fraction --> min with the gradient of the mole fraction.
- **Width and grid.** The thesis's four desorption times come back to 0.7 <!-- claim: c10_gap --> min. From 10 to 20 cells the time to `80 °C` changes by 0.16 <!-- claim: c12_change --> min (`0.1 min` was allowed).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (isotherms, the two-dimensional model, the uniform-gas limit, the hand balance, `standstill` for reuse, and the numbers of the page as functions of the runs), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
