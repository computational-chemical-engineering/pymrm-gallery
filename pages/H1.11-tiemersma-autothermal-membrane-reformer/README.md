# H1.11: Tiemersma et al. (2006): a bare inlet keeps a palladium membrane out of the hot spike, not below the temperature at which the bed settles

Autothermal reforming of methane (steam and a little oxygen) in an adiabatic packed bed with a palladium membrane wall. The page solves the model of the paper in one dimension with axial dispersion and asks how long the part without membrane must be, what it costs, and at which temperature the membrane works behind it.

- **Structures:** `S3` (steady dispersed bed), `S10` (adiabatic equilibrium as an algebraic system)
- **Reference:** T. P. Tiemersma, C. S. Patil, M. van Sint Annaland and J. A. M. Kuipers, Chem. Eng. Sci. 61, 1602-1616 (2006), doi `10.1016/j.ces.2005.10.004` (journal page = PDF page + 1601). Limit of the membrane: Gallucci et al., Top. Catal. 51 (2008), part 1, p. 134, and part 2, p. 155; Medrano et al., Int. J. Hydrogen Energy 39 (2014), p. 4734.
- **Data:** Figs. 7, 9, 10, 12 and 13, digitised from vector graphics: model curves of the paper, no measurements. NIST data from page `D3.8`. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In a packed bed that reforms methane with steam and a little oxygen, a palladium membrane meets two high temperatures. The first is a spike at the inlet, and Tiemersma et al. (2006) advise to keep that part bare: with their feed and flow, near `1 bar`, the bed falls below `700 °C` within 6 <!-- claim: c4_length_max --> mm of a `600 mm` tube, and leaving `6 mm` bare costs 0.3 <!-- claim: loss_base --> % of the hydrogen. The second is the level at which the bed settles behind the spike, the adiabatic equilibrium temperature of the feed, here 650 <!-- claim: level_inlet_C --> °C; a longer bare inlet does not lower it. The level rises with pressure, to `700 °C` at 3.3 <!-- claim: c6_P700 --> bar. A membrane that must stay cooler needs less oxygen, more steam or oxygen fed in stages.**

- **Conditions.** The level is the hottest temperature behind the spike for O2/CH4 of `0.379` and `0.40`; at `1.1 bar` that ends at 0.403 <!-- claim: flip_o2 -->. The limit of `700 °C` is a typical printed value (`600` to `700 °C` in the sources). For `600 °C` even the bed near `1 bar` settles too high. All of this is a model; the paper gives no measurement.
- **Length.** 3.5 <!-- claim: length_min --> to 5.5 <!-- claim: c4_length_max --> mm over the scanned conductivities, mixing and effectiveness factors; 6.7 <!-- claim: length_reform_half --> mm with half the reforming rate, and 25 <!-- claim: length_flow10 --> mm at ten times the flow.
- **Cost.** The hydrogen lost can be made up with 4.8 <!-- claim: extra_6mm --> mm more tube.
- **Oxygen in stages** lowers the first level, but every injection point has its own spike, and the bed delivers 13 <!-- claim: staged_less_3 --> % (three stages) or 22 <!-- claim: staged_less_10 --> % (ten) less hydrogen.
- **Credit.** The bare inlet and its length below `1 cm` are the paper's. The level as adiabatic equilibrium is textbook (see `D3.8`).
- **Without effect on a result:** the sign of the heat source in Table 2 and the unit of the shift constant in Table 3 are read as the rate laws need them.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (thermochemistry, the level, the bed, plug flow, collocation, the staged tube, and the studies as functions that the break table calls with a defect), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
