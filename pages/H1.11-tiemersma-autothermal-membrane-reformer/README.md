# H1.11: Tiemersma et al. (2006): a bare inlet keeps a palladium membrane out of the hot spike, not below the temperature at which the bed settles

Autothermal reforming of methane (steam and a little oxygen) in an adiabatic packed bed with a palladium membrane wall. The page solves the model of the paper in one dimension with axial dispersion and asks how long the part without membrane must be, what it costs, and at which temperature the membrane works behind it.

- **Structures:** `S3` (steady dispersed bed), `S10` (adiabatic equilibrium as an algebraic system)
- **Reference:** T. P. Tiemersma, C. S. Patil, M. van Sint Annaland and J. A. M. Kuipers, Chem. Eng. Sci. 61, 1602-1616 (2006), doi `10.1016/j.ces.2005.10.004` (journal page = PDF page + 1601). Limit of the membrane: Gallucci et al., Top. Catal. 51 (2008), part 1, p. 134, and part 2, p. 155; Medrano et al., Int. J. Hydrogen Energy 39 (2014), p. 4734.
- **Data:** Figs. 7, 9, 10, 12 and 13, digitised from vector graphics: model curves of the paper, no measurements. NIST data from page `D3.8`. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A palladium membrane in a packed bed that reforms methane with steam and a little oxygen must stand the temperature at which the bed settles; leaving the inlet bare does not lower it. In this page's model of the bed of Tiemersma et al. (2006), with their feed, flow, catalyst and membrane and near `1 bar`, the bed settles at 650 <!-- claim: level_inlet_C --> °C, the adiabatic equilibrium temperature of the feed; at 3.3 <!-- claim: c6_P700 --> bar it settles at `700 °C`, a typical limit for such membranes. Before that comes a hot spike at the inlet, and the paper advises to keep the membrane out of it: here the bed is below `700 °C` within 6 <!-- claim: c4_length_max --> mm of a `600 mm` tube, and leaving `6 mm` bare costs 0.3 <!-- claim: loss_base --> % of the hydrogen. Less oxygen, more steam, a colder feed or a lower pressure than here lowers the temperature at which the bed settles.**

- **For which feeds.** These numbers are for the paper's feed (O2/CH4 `0.379`, H2O/CH4 `1.621`, `600 °C`). The settled temperature is also the hottest one behind the spike, up to O2/CH4 = 0.403 <!-- claim: flip_o2 --> at `1.1 bar` (feed at `600 °C`, H2O/CH4 = 2 - O2/CH4). A bed with a membrane can end hotter than its adiabatic equilibrium: at `1.1 bar` by 16 <!-- claim: end_above_steam3 --> K for O2/CH4 `0.40` with H2O/CH4 `3`, and by 17 <!-- claim: end_above_hot --> K for the paper's feed entering at `700 °C`.
- **Limit of the membrane.** The sources print `600` to `700 °C`. For `600 °C` even the bed near `1 bar` settles too high.
- **Bare length.** It is 3.5 <!-- claim: length_min --> to 5.5 <!-- claim: c4_length_max --> mm over the scanned conductivities, mixing and effectiveness factors, 6.7 <!-- claim: length_reform_half --> mm with half the reforming rate, and 25 <!-- claim: length_flow10 --> mm at ten times the flow and the same pressure profile.
- **Oxygen in stages.** From `20 mm` behind the last injection the bed reaches 616 <!-- claim: staged_last_3 --> °C with three stages and 607 <!-- claim: staged_last_10 --> °C with ten, against 645 <!-- claim: staged_last_1 --> °C with all oxygen at the inlet. The same tube with the same total oxygen delivers 13 <!-- claim: staged_less_3 --> % and 22 <!-- claim: staged_less_10 --> % less hydrogen (later oxygen at `873 K`); the paper gives `21 %` for ten stages.
- **Origin.** All of this is a model; the paper gives no measurement. The advice on the inlet, the overshoot shorter than `1 cm` and the equilibrium behind it are the paper's. The adiabatic equilibrium temperature is textbook (see `D3.8`).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (thermochemistry, the level, the bed, plug flow, collocation, the staged tube, and the studies as functions that the break table calls with a change), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
