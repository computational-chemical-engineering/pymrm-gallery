# A2.11: Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation

Delgado's correlation for the axial dispersion of liquids, scored on the measurements in his figures; the simulated coefficients of Augier, Idoux and Delenne and of Maier et al. beside it; and a bed with slowly exchanging liquid, fitted to measurements at four distances from the inlet of one bed and solved with pymrm, as a test of the short simulated bed.

- **Structures:** `S4` (transient convection and dispersion in one dimension, with a second concentration field)
- **Reference:** J. M. P. Q. Delgado, Heat Mass Transfer 42, 279-310 (2006), doi `10.1007/s00231-005-0019-0`; F. Augier, F. Idoux and J. Y. Delenne, Chem. Eng. Sci. 65, 1055-1064 (2010), doi `10.1016/j.ces.2009.09.059`; R. S. Maier et al., Phys. Fluids 12, 2065-2079 (2000), doi `10.1063/1.870452`; D. L. Koch and J. F. Brady, J. Fluid Mech. 154, 399-427 (1985), doi `10.1017/s0022112085001598`; N. W. Han, J. Bhakta and R. G. Carbonell, AIChE J. 31, 277-288 (1985), doi `10.1002/aic.690310215`; F. Augier, C. Laroche and E. Brehon, Sep. Purif. Technol. 63, 466-474 (2008). The other measurements that Delgado plots are cited to their origin in the sidecars and were not consulted.
- **Data:** points read from Han Fig. 9, Delgado Figs. 2, 7 and 8, Augier Figs. 14 and 15 and Maier Fig. 9, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The axial dispersion coefficient says how much a dissolved substance spreads along a packed column. In a liquid it can be several times larger than a simple rule says, and Delgado (2006) gives a correlation of measurements that contains this through the Schmidt number (kinematic viscosity over diffusivity). Augier, Idoux and Delenne (2010) computed it for a liquid in a bed `16` particle diameters long without a column wall, report good agreement with the simple rule, and warn that so short a bed can lead to errors. **Read from their figure, their coefficient is 3.8 <!-- claim: sc300_low_min --> to 5.3 <!-- claim: c3_max --> times smaller than Delgado's correlation gives at the three lowest flow rates and 1.4 <!-- claim: sc300_high_min --> to 3.3 <!-- claim: c4_max --> times smaller at the four highest (Schmidt numbers `300` to `700`); at the second to fourth flow rates, measurements at four distances from the inlet of one bed (Han and co-workers, 1985), carried to `16` diameters with a model, allow that the short bed accounts for a part or all of this.** So for a long column of liquid use the correlation, which rests on measured columns, and not the coefficient of such a short simulated bed.

- **Beside the measured points** (Sc `754`, the correlation's fit) the simulated $Pe_L$ is 2.5 <!-- claim: c17_min --> to 5.4 <!-- claim: c17_max --> times as high. At `Pe_m = 70` the published measurements scatter and include it.
- **The short bed:** at `Pe_m = 1421` the model variants that fit about equally well give $Pe_L$ 1.5 <!-- claim: span_1421_min --> to 3.9 <!-- claim: span_1421_max --> at `16.4` diameters; the simulation has `2.34`. The nearest measurement is at `73.4`. Another simulation without a wall (Maier and co-workers, 2000) is also low, although its authors saw a plateau after about `3` diameters.
- **With a wall** the simulation is within 9.0 % <!-- claim: c5_wall_dev --> of the correlation at low flow (Sc `700`) and 10 % <!-- claim: wall300_below_min --> to 21 % <!-- claim: wall300_below_max --> below it at `300`. This does not show that the wall is the cause.
- **Limits.** All points were read from figures. The paper states a Schmidt number of `700`; its axes give about 330 <!-- claim: sc_fig_round -->.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the equations, the transform and its inversion, the fits, the pymrm bed, the studies for the break table and the two reuse functions), `test_model.py`, `data/` (seven digitised figures and the check values, each with a provenance sidecar).
