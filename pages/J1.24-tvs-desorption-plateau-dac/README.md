# J1.24: Wurzbacher et al. (2016): why the middle of a humid bed stays at 42 °C during vacuum desorption

Wurzbacher, Gebald, Brunner and Steinfeld (2016) heated a square bed of a CO2 sorbent, loaded from humid air, from its walls under vacuum and modelled it in two dimensions. The page rebuilds the model from the printed equations and asks at which temperature the middle stands still, and why there.

- **Structures:** `S4`, `S6`, `S10` (a transient in two space directions; isotherms that couple all fields; an outflow fixed by the constant pressure)
- **Reference:** J. A. Wurzbacher, C. Gebald, S. Brunner and A. Steinfeld, Chem. Eng. J. 283, 1329-1338 (2016), doi `10.1016/j.cej.2015.08.035`, with its supporting information. Of the thesis of J. A. Wurzbacher (Diss. ETH No. 22172, 2015, doi `10.3929/ethz-a-010432423`) pages 62, 87, 94, 107, 120 and 121 were read.
- **Data:** wall temperature (Fig. 2), crossing times (Fig. S7), two loadings (Fig. 4b) and four desorption times (thesis, Fig. 5-26), all DIGITISED (tier 4); the measured centre curve is loaded from `J1.15`; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When a bed of this sorbent, loaded with CO2 and water from humid air at `20 °C`, is heated from its walls under vacuum, its middle warms within minutes and then stands still: near `42 °C` for about half an hour in the run of Wurzbacher et al. (2016) at `62 mbar`.** Read that temperature as a sign of pressure and moisture, not of good or bad heating: vapour driven off elsewhere in the bed is taken up in the cold middle and warms it until the sorbent is in equilibrium with vapour at the pump pressure. A heat balance by hand puts the level `1` to `2 °C` above the measured one, and at most `1.2 °C` above the start of the standstill in the paper's model, for `25` to `100 mbar` and air of `40` to `80 %` humidity. In that model a hotter wall, a narrower bed or a better conductor ends the standstill sooner but hardly moves its level. So watch for its end, not for its level: the middle warms further only when heat from the walls has driven off enough of its water.

- **Who says what.** The authors explain the standstill by the heat that desorption of water takes up (p. 1334) and the quick warming by re-adsorption (p. 1336). The page adds the temperature: 42.9 <!-- claim: c3_level --> °C by hand, 42.45 <!-- claim: c1_level --> °C at the top of the modelled standstill, 41.2 <!-- claim: c6_low --> to 41.8 <!-- claim: c6_high --> °C measured.
- **Range.** Over nine cases, loaded at `20 °C`, hand minus model is 0.43 <!-- claim: c2_min --> to 1.11 <!-- claim: c2_max --> K. Loaded at `10 °C` it is 1.5 <!-- claim: c15_cold_min --> to 2.0 <!-- claim: c15_cold_max --> K.
- **One test.** One thermocouple curve of one run is the only measurement. It stays between `41` and `43 °C` for 29 <!-- claim: c6_band --> min, the model for 38 <!-- claim: c1_band --> min.
- **Diffusion.** The gap between two curves of Fig. S7 corresponds to the density gradient in the printed diffusion law (0.09 <!-- claim: c7_density --> min rms; with mole fractions 1.5 <!-- claim: c7_fraction --> min). It does not touch the level.
- **Width.** The four desorption times of the thesis come back within 0.8 <!-- claim: c10_gap --> min.
- **Limits.** The model's waiting times differ from the measured ones in both directions, cause not established. The vapour pressure formula is CHOSEN. From 10 to 20 cells a side the time to `80 °C` changes by 0.16 <!-- claim: c12_change --> min, which misses the rule of `0.1 min` set before the run.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (isotherms, the two-dimensional model, the uniform-gas limit, the hand balance, `standstill` for reuse, and the numbers of the page as functions of the runs), `test_model.py`, `data/` (digitised figures and check values, each with a provenance sidecar).
