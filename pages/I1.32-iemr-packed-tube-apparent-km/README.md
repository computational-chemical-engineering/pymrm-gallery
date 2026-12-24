# I1.32: Abdul Halim, Szita and Baganz (2013): one film cannot explain the apparent Km of two immobilised enzymes

A tube of `500 um` by `5 cm` is packed with agarose beads that carry an enzyme. The apparent Michaelis constants of two enzymes, fitted at five flow rates, fall as the flow rises. The paper suggests a liquid film around the beads and asks for further investigation. The page computes what a film does in the printed bed, for both enzymes, and compares other descriptions of the 40 digitised conversions.

- **Structures:** `S3`, `S8` (convection along the bed, a resolved bead in every axial cell)
- **Reference:** A. Abdul Halim, N. Szita and F. Baganz, Journal of Biotechnology 168, 567-575 (2013), doi `10.1016/j.jbiotec.2013.09.001` (journal page = PDF page + 566). Lilly, Hornby and Crook (1966) and Toda (1975) are cited by the paper, not consulted.
- **Data:** Figs. 6, 7 and 8, DIGITISED (tier 4), and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Abdul Halim, Szita and Baganz (2013) ran two enzymes, one at a time, on beads in a packed microtube, and found that the fitted Michaelis constant (the substrate concentration at half the maximum rate) of each falls when the flow is raised from `2` to `30 µL/min`: by about 48 <!-- claim: printed_GA --> and 94 <!-- claim: printed_ERY --> mM, read from their Fig. 8. They suggest a liquid film around the beads, which a faster flow makes thinner, and call for further investigation. This page computes that a film that lets through what the first enzyme converts changes the constant of the second, whose printed capacity (maximum rate per tube volume) is 46 <!-- claim: capacity_ratio --> times lower, by at most about 3 <!-- claim: same_ERY_bound --> mM in the same kind of bed. The slower reaction draws too little substrate through the film to lower the concentration behind it, so one such film cannot explain both changes. What causes them is not established.**

- **Conditions.** Same beads, tube and flow rates, both enzymes over the same part of the tube, a second film coefficient at least `0.5` times the first, no film resistance at `30 µL/min`. With no kinetics, the first film coefficient is at least 0.0028 <!-- claim: bound_film --> 1/s.
- **This film and the data.** With the printed capacity as true rate it makes the paper's fit return 18.7 <!-- claim: film_capacity_returned --> mM/min instead of `12.88`; matching both changes the second enzyme's three numbers to 0.52 <!-- claim: matched_ERY_same -->, 0.63 <!-- claim: matched_ERY_scaled --> and 1.04 <!-- claim: matched_ERY_half --> mM.
- **Textbook film.** The changes are 0.2 <!-- claim: film_GA_change --> mM (at most 1.6 <!-- claim: scan_GA_max_value --> mM over the scanned beds) and at most 0.03 <!-- claim: scan_ERY_change_max --> mM.
- **Fits (no cause).** From the two end lines neither fall is resolved: 48 <!-- claim: fall_GA --> ± 53 <!-- claim: fall_GA_half --> and 98 <!-- claim: fall_ERY --> ± 120 <!-- claim: fall_ERY_half --> mM (95 %). One constant with one capacity misses the 20 points by 20.7 % <!-- claim: GA_one_rms --> and 43.8 % <!-- claim: ERY_one_rms -->. A constant amount of product in every sample describes each enzyme with one constant at least about as well as a constant per flow rate: AICc difference -3.3 <!-- claim: GA_aicc_difference --> (-9.0 <!-- claim: GA_fig7_aicc_difference --> with the Fig. 7 readings) and -22.5 <!-- claim: ERY_aicc_difference -->. At `30 µL/min` that offset would be 23 % <!-- claim: offset_share_GA_min --> to 66 % <!-- claim: offset_share_GA_max --> and 59 % <!-- claim: offset_share_ERY_min --> to 98 % <!-- claim: offset_share_ERY_max --> of the measured products, with constants of 409 <!-- claim: offset_km_GA --> and 358 <!-- claim: offset_km_ERY --> mM, above every value of Fig. 8. It fits; that does not make it likely. The paper reports no blank.
- **Conflicts in the paper.** Fig. 7 (p. 573) labels -ln(1-f) as ln(1-f). C/Q (p. 572) needs the capacity times the tube volume. One transaminase point is `0.330 mM` in Fig. 6b and `0.362 mM` in Fig. 7b.
- **Limits.** Voidage, diffusivities and co-substrate constants are CHOSEN or scanned. The fits rest on digitised points. All thresholds were set with the values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the bed-and-bead model, the exact film integral, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
