# J1.24: Wurzbacher et al. (2016): why the middle of a humid bed stays at 42 °C during vacuum desorption

Wurzbacher, Gebald, Brunner and Steinfeld (2016) heated a square bed of a CO2 sorbent, which had taken up CO2 and water from humid air, from its walls under vacuum and modelled it in two dimensions. The page rebuilds the model from the printed equations and asks at which temperature the middle stands still, and why there.

- **Structures:** `S4`, `S6`, `S10` (a transient in two space directions; isotherms that couple all fields; an outflow fixed by the constant pressure)
- **Reference:** J. A. Wurzbacher, C. Gebald, S. Brunner and A. Steinfeld, Chem. Eng. J. 283, 1329-1338 (2016), doi `10.1016/j.cej.2015.08.035`, with its supporting information. Of the thesis of J. A. Wurzbacher (Diss. ETH No. 22172, 2015, doi `10.3929/ethz-a-010432423`) pages 62, 74, 87, 94, 100, 107, 120 and 121 were read.
- **Data:** wall temperature (Fig. 2), crossing times (Fig. S7) and four desorption times (thesis, Fig. 5-26), all DIGITISED (tier 4); the measured centre curve is loaded from `J1.15`; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When a bed of this sorbent, a porous solid that has taken up CO2 and water from humid air at `20 °C`, is pumped down and heated from its walls, its middle warms within minutes and then stands still: between `41` and `43 °C` for about half an hour in the run of Wurzbacher et al. (2016) at `62 mbar`.** The authors measured and modelled this, and explain it by water that the cold middle first takes up and later gives off. The page adds why it stops there: the uptake warms the sorbent until it is in equilibrium with vapour at the pump pressure, and a heat balance by hand puts that temperature `1` to `2 °C` above the measured one. In the model it follows the pump pressure and the humidity and temperature of the loading air; at the conditions of that run a hotter wall, a narrower bed or a better conductor hardly changes where the standstill starts, but ends it sooner. So watch for its end, not for its level: the middle warms further only when heat from the walls has driven off enough of its water.

- **Who says what.** The authors measured the level, find it "precisely predicted" by their model (p. 1335) and explain it by the heat that desorption takes up (p. 1334). The page adds a hand calculation of it, 42.9 <!-- claim: c3_level --> °C, against 42.45 <!-- claim: c1_level --> °C in the model and 41.2 <!-- claim: c6_low --> to 41.8 <!-- claim: c6_high --> °C measured.
- **Range.** In nine cases, loaded at `20 °C`, hand minus model at the start of the standstill is 0.43 <!-- claim: c2_min --> to 1.11 <!-- claim: c2_max --> K. Loaded at `10 °C` it is 1.5 <!-- claim: c15_cold_min --> to 2.0 <!-- claim: c15_cold_max --> K at `62 mbar` and 3.9 <!-- claim: c15_cold_100 --> K at `100 mbar` and `40 %`. At `100 mbar`, `40 %` and a wall scaled to `60 °C` the middle never stands still: it passes the hand value after 56 <!-- claim: c19_pass --> min.
- **One test.** Only one thermocouple curve of one run was measured. It stays between `41` and `43 °C` for 29 <!-- claim: c6_band --> min, the model for 38 <!-- claim: c1_band --> min.
- **Diffusion.** The gap between two curves of Fig. S7 corresponds to the density gradient in the printed diffusion law (0.09 <!-- claim: c7_density --> min rms; with mole fractions 1.5 <!-- claim: c7_fraction --> min).
- **Width.** The four desorption times of the thesis come back; the largest difference is 0.7 <!-- claim: c10_gap --> min.
- **Limits.** The model's waiting times differ from the measured ones in both directions, cause not established. From 10 to 20 cells the time to `80 °C` changes by 0.16 <!-- claim: c12_change --> min, against `0.1 min` allowed before the run.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (isotherms, the two-dimensional model, the uniform-gas limit, the hand balance, `standstill` for reuse, and the numbers of the page as functions of the runs), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
