# A2.11: Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation

Delgado's correlation for the axial dispersion of liquids, scored on the measurements in his figures; the simulated coefficients of Augier, Idoux and Delenne and of Maier et al. beside it; and a bed with slowly exchanging liquid, fitted to measurements at four distances from the inlet of one bed and solved with pymrm, as a test of the short simulated bed.

- **Structures:** `S4` (transient convection and dispersion in one dimension, with a second concentration field)
- **Reference:** J. M. P. Q. Delgado, Heat Mass Transfer 42, 279-310 (2006), doi `10.1007/s00231-005-0019-0`; F. Augier, F. Idoux and J. Y. Delenne, Chem. Eng. Sci. 65, 1055-1064 (2010), doi `10.1016/j.ces.2009.09.059`; R. S. Maier et al., Phys. Fluids 12, 2065-2079 (2000), doi `10.1063/1.870452`; D. L. Koch and J. F. Brady, J. Fluid Mech. 154, 399-427 (1985), doi `10.1017/s0022112085001598`. The measurements that Delgado plots are cited to their origin in the sidecars and were not consulted.
- **Data:** points read from Delgado Figs. 2, 7 and 8, Augier Figs. 14 and 15 and Maier Fig. 9, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The axial dispersion coefficient says how much a dissolved substance spreads along a packed column. In a liquid it can be several times larger than a simple rule says, and Delgado (2006) gives a correlation of measurements that contains this through the Schmidt number (kinematic viscosity over diffusivity). Augier, Idoux and Delenne (2010) computed it for a liquid in a short bed without a column wall and report good agreement with the simple rule, which, as they note, generally fits gases better than liquids. **Read from their figure, their coefficient is 3.8 <!-- claim: sc300_low_min --> to 5.3 <!-- claim: c3_max --> times smaller than Delgado's correlation gives at the three lowest flow rates and 1.4 <!-- claim: sc300_high_min --> to 3.3 <!-- claim: c4_max --> times smaller at the four highest; these ranges cover Schmidt numbers from `300` to `700`, because the paper states `700` while the axes of its figures, read with its printed definitions, give about 330 <!-- claim: sc_fig_round -->.** The cause is open: another simulation without a wall (Maier and co-workers, 2000) also gives little spreading, and a theory without a wall (Koch and Brady, 1985) gives more; for a long column of liquid use the correlation, which rests on measured columns, and not the coefficient of such a simulation.

- **Beside the measured points** (Sc `754`, the correlation's fit) the simulated $Pe_L$ is 2.5 <!-- claim: c17_min --> to 5.4 <!-- claim: c17_max --> times as high; other laboratories' data (Fig. 6, by eye) include it at `Pe_m = 70`, not from `1421` up.
- **With a wall** the simulation is within 9.0 % <!-- claim: c5_wall_dev --> of the correlation at low flow (Sc `700`) and 10 % <!-- claim: wall300_below_min --> to 21 % <!-- claim: wall300_below_max --> below it at `300`; this does not show that the wall is the cause.
- **The short bed:** at `Pe_m = 70` no variant fitting the measured beds explains the gap (at least 3.0 <!-- claim: c8_70_least --> times remain); at `1421` there is no answer; a model that meets the highest flow rates is 1.1 <!-- claim: jv_ratio_min --> to 1.5 <!-- claim: jv_ratio_max --> times too high in $Pe_L$ for the beds of Jacques and Vermeulen.
- **Limits.** All points were read from figures.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations, the transform and its inversion, the fits, the pymrm bed, the studies for the break table and the two reuse functions), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
