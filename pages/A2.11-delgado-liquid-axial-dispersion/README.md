# A2.11: Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation

Delgado's correlation for the axial dispersion of liquids, scored on the measurements in his figures; the simulated coefficients of Augier, Idoux and Delenne and of Maier et al. beside it; and a bed with slowly exchanging liquid, fitted to measured beds of four lengths and solved with pymrm, as a test of the short simulated bed.

- **Structures:** `S4` (transient convection and dispersion in one dimension, with a second concentration field)
- **Reference:** J. M. P. Q. Delgado, Heat Mass Transfer 42, 279-310 (2006), doi `10.1007/s00231-005-0019-0`; F. Augier, F. Idoux and J. Y. Delenne, Chem. Eng. Sci. 65, 1055-1064 (2010), doi `10.1016/j.ces.2009.09.059`; R. S. Maier et al., Phys. Fluids 12, 2065-2079 (2000), doi `10.1063/1.870452`; D. L. Koch and J. F. Brady, J. Fluid Mech. 154, 399-427 (1985), doi `10.1017/s0022112085001598`. The measurements that Delgado plots are cited to their origin in the sidecars and were not consulted.
- **Data:** points read from Delgado Figs. 2, 7 and 8, Augier Figs. 14 and 15 and Maier Fig. 9, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

How much a dissolved substance spreads along a packed column is expressed by the axial dispersion coefficient, and in a liquid this can be 5.6 <!-- claim: c1_max_factor --> times as large as a simple rule says; Delgado (2006) gives a correlation of the measurements that contains this through the Schmidt number (kinematic viscosity over diffusivity). Augier, Idoux and Delenne (2010) computed the flow of a liquid between the particles of a bed without a column wall and found this coefficient in good agreement with that simple rule, which, as they note, generally fits gases better than liquids. **Beside Delgado's correlation, at the Schmidt number of 700 that they state, their coefficient without a wall, read from their figure, is 4.3 <!-- claim: c3_min --> to 5.3 <!-- claim: c3_max --> times smaller at the three lowest flow rates and 2.0 <!-- claim: c4_min --> to 3.3 <!-- claim: c4_max --> times smaller at the four highest.** An earlier simulation without a wall (Maier and co-workers, 2000) also lies near the simple rule at high flow, but a theory without a wall (Koch and Brady, 1985) agrees well with measurements in its authors' own comparison, so the cause of the gap is open. Until it is known, do not take the coefficient of such a simulation for that of a column: for a long column of liquid use the correlation, which rests on measured columns.

- **Without the correlation** the picture is the same: the simulated $Pe_L$ is 2.5 <!-- claim: c17_min --> to 5.4 <!-- claim: c17_max --> times the measured one at Schmidt number `754`. At `300`, the paper's lowest, the four highest flow rates differ by 1.4 <!-- claim: sc300_high_min --> to 2.5 <!-- claim: sc300_high_max --> only.
- **With a wall** the same simulation lies within 9.0 % <!-- claim: c5_wall_dev --> of the correlation at its four lowest flow rates and gives more spreading above.
- **The short bed** (`16.4` particle diameters) can account for the four highest flow rates in a fitted model that returns to the rule by construction. At the lowest flow rate and at `Pe_m = 1421` the simulation stays at least 1.56 <!-- claim: c8_70_least --> and 1.66 <!-- claim: c8_1421_least --> times the prediction, unless the shortest measured bed is left out or the measurements carry about `10` particle diameters of extra spread.
- **In a long column** at Schmidt number `700` a front is about twice as wide as the rule says: 2.13 <!-- claim: width_1421 --> times at `Pe_m = 1421`.
- **Misprint.** Augier's Eq. 18 (transverse coefficient) prints `0.14` where Delgado's Eq. 44b has `14`.
- **Limits.** All points were read from figures.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations, the transform and its inversion, the fits, the pymrm bed, the studies for the break table and the two reuse functions), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
