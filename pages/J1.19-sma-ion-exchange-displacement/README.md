# J1.19: Steric mass-action ion exchange: the salt that each displaced protein sees

Brooks and Cramer (1992) describe protein ion exchange with the steric mass-action (SMA) isotherm and give a closed form for the developed displacement train, including the salt that the displacer sets free. The page recomputes the train, solves a transient column with the same isotherm, and compares the closed form with the simulated (Fig. 4) and the measured (Fig. 6) train of the paper.

- **Structures:** `S4` (transient), `S5` (convection-dominated), `S10` (implicit isotherm, one scalar equation per cell)
- **Reference:** C. A. Brooks and S. M. Cramer, AIChE J. 38(12), 1969-1978 (1992), doi `10.1002/aic.690381212` (journal page = PDF page + 1968). Gadam et al. (1992), the origin of the parameters, and Jayaraman et al. (1992), the origin of the experiment, are cited by the paper, not consulted. Osberghaus et al. (2012), J. Chromatogr. A 1233, 54-65, is cited for a column model with this isotherm.
- **Data:** Figs. 4 and 6, DIGITISED (tier 4), with the rotation of the scan removed; Fig. 4 is a simulation, Fig. 6 a measurement read second hand; check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Proteins that a displacer pushes along an ion-exchange column travel in salt that the displacer itself has set free. Brooks and Cramer (1992) give this salt in closed form. At the parameters of their Fig. 4 and a carrier of `75 mM` it is 120 <!-- claim: c1_salt_chy_round --> mM around alpha-chymotrypsinogen and 116 <!-- claim: c1_salt_cyt_round --> mM around cytochrome-c, as they print. Leaving the salt at `75 mM` would put the plateau concentrations of the two proteins 105 <!-- claim: c3_excess_chy --> % and 43 <!-- claim: c3_excess_cyt --> % too high. A transient column model with the same isotherm, which the paper leaves for later work, reaches the closed-form train from a clean bed.** The effect and the warning are the paper's (p. 1976); the two percentages and the transient are this page's.

- **Simulated train (Fig. 4).** All 8 <!-- claim: c4_inside --> levels that do not depend on the feed agree within the reading error. The two zone widths correspond to a feed of 0.482 <!-- claim: c4_feed_chy --> and 0.852 <!-- claim: c4_feed_cyt --> mM, not to the `0.74` and `0.88 mM` of Fig. 6; the salt at the feed front, a weak reading, agrees. The paper does not print the feed of this simulation.
- **Measured train (Fig. 6).** The salt ahead of the train and around the first protein agrees within the reading error. Around cytochrome-c it differs by -3.8 <!-- claim: c5_salt_cyt --> mM and behind the displacer front by 4.1 <!-- claim: c5_salt_behind --> mM; the protein plateaus differ by -9.4 <!-- claim: c5_C_chy --> % and 15.2 <!-- claim: c5_C_cyt --> %. No cause is given. The eluted amounts, spread over the feed volume, are 0.479 <!-- claim: c5_feed_chy --> and 0.860 <!-- claim: c5_feed_cyt --> mM, close to the feed that Fig. 4 corresponds to.
- **Position.** With the printed column size the displacer appears 0.35 <!-- claim: c4_front_gap --> mL later than in Fig. 4. The cause is not established.
- **Column.** On 400 cells the cytochrome-c plateau misses the planned window of `1e-5`; a smaller time step removes the miss. The heights of the zone edges and of the transient peaks do not settle on the grids used.
- **Readings of the print.** The exponent of Eq. 13 carries the index `a` where Eqs. 14a to 14c have the component's own; the capital delta of Eqs. 32, 40 and 41 is the slope of Eq. 31. Neither changes a result.
- **Limits.** One parameter set, one carrier, one displacer concentration; no dispersion and no mass-transfer resistance.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the closed form, the second route, the column, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the two digitised figures and the check values, each with a provenance sidecar).
