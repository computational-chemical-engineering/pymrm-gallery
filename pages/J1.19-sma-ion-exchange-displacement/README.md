# J1.19: Steric mass-action ion exchange: the salt that each displaced protein sees

Brooks and Cramer (1992) describe protein ion exchange with the steric mass-action (SMA) isotherm and give a closed form for the developed displacement train, including the salt that the displacer sets free. The page recomputes the train, solves a transient column with the same isotherm, and compares the closed form with the simulated (Fig. 4) and the measured (Fig. 6) train of the paper.

- **Structures:** `S4` (transient), `S5` (convection-dominated), `S10` (implicit isotherm, one scalar equation per cell)
- **Reference:** C. A. Brooks and S. M. Cramer, AIChE J. 38(12), 1969-1978 (1992), doi `10.1002/aic.690381212` (journal page = PDF page + 1968). Gadam et al. (1992), the origin of the parameters, and Jayaraman et al. (1992), the origin of the experiment, are cited by the paper, not consulted. Osberghaus et al. (2012), J. Chromatogr. A 1233, 54-65, is cited for a column model with this isotherm.
- **Data:** Figs. 4 and 6, DIGITISED (tier 4), with the rotation of the scan removed; Fig. 4 is a simulation, Fig. 6 a measurement read second hand; check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In displacement chromatography a strongly bound displacer drives the feed proteins out of an ion-exchange column as a row of adjacent pure zones, and each displacer molecule that binds sets salt free, so the proteins travel in more salt than the carrier holds. Brooks and Cramer (1992) give that salt, and the concentration of each zone, in closed form. At their Fig. 4 parameters, with a `75 mM` carrier and `0.75 mM` displacer, the salt is 120 <!-- claim: c1_salt_chy_round --> mM around alpha-chymotrypsinogen and 116 <!-- claim: c1_salt_cyt_round --> mM around cytochrome-c, as they print. Taking the zone concentrations at the salt of the carrier instead, as if no salt were set free, puts them 105 <!-- claim: c3_excess_chy --> % and 43 <!-- claim: c3_excess_cyt --> % too high. A transient column model with the same isotherm and no mass-transfer resistance develops the same train from a clean bed.**

The effect and the warning are the paper's (p. 1976); the two percentages and the transient for this case are this page's. Half-unit rounding of the printed isotherm parameters and the capacity puts the excesses between 97 <!-- claim: c3_low_chy --> and 114 <!-- claim: c3_high_chy --> % and between 41 <!-- claim: c3_low_cyt --> and 44 <!-- claim: c3_high_cyt --> %.

- **Simulated train (Fig. 4), the authors' simulation.** All 8 <!-- claim: c4_inside --> feed-independent levels agree with the closed form within the reading error. The zone widths correspond to a feed of about 0.48 <!-- claim: c4_feed_chy --> ± 0.01 <!-- claim: c4_feed_err_chy --> and 0.85 <!-- claim: c4_feed_cyt --> ± 0.02 <!-- claim: c4_feed_err_cyt --> mM, not the printed `0.74` and `0.88 mM`.
- **Measured train (Fig. 6).** Fig. 6 reprints Jayaraman et al.'s experiment (1992), from the same laboratory. The salt ahead of the train and around the first protein lies within the 0.56 mM reading error; the salt differs by -3.8 <!-- claim: c5_salt_cyt --> mM around cytochrome-c and by 4.1 <!-- claim: c5_salt_behind --> mM behind the displacer front, and the two plateaus differ by -9.4 <!-- claim: c5_C_chy --> % and 15.2 <!-- claim: c5_C_cyt --> %. No cause is given. The bars hold 65 <!-- claim: c5_recovered_chy --> % and 98 <!-- claim: c5_recovered_cyt --> % of the printed feed. Spread over `0.9 mL` that is 0.48 <!-- claim: c5_feed_chy --> and 0.86 <!-- claim: c5_feed_cyt --> mM, close to the feed that the widths of Fig. 4 correspond to.
- **Position.** At the dead volume read from Fig. 4, `1.217 mL`, the rest of the printed column being stationary phase (phase ratio 0.613 <!-- claim: c4_beta_col -->), the displacer should appear 0.32 <!-- claim: c4_front_gap --> mL later than drawn; Fig. 4 itself corresponds to 0.544 <!-- claim: c4_beta -->. The cause is not established.
- **Column.** The zone middles reach the closed form within 1.1e-4 <!-- claim: c6_gap_coarse --> on 100 cells and within `1e-4` on 200 and 400; on 400 the cytochrome-c plateau misses the planned `1e-5` window, which a fifth of the time step at 200 cells removes (5.5e-6 <!-- claim: c6_gap_small_step -->). Edge and peak heights do not settle.
- **Limits.** One parameter set, one carrier, one displacer concentration; no dispersion, no mass transfer.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the closed form, the second route, the column, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the two digitised figures and the check values, each with a provenance sidecar).
