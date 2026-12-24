# I1.32: Abdul Halim, Szita and Baganz (2013): one film cannot explain the apparent Km of two immobilised enzymes

A tube of `500 um` by `5 cm` is packed with agarose beads that carry an enzyme. The apparent Michaelis constants of two enzymes, fitted at five flow rates, fall as the flow rises. The paper suggests a liquid film around the beads and asks for further investigation. The page computes what a film does in the printed bed, for both enzymes, and compares other descriptions of the 40 digitised conversions.

- **Structures:** `S3`, `S8` (convection along the bed, a resolved bead in every axial cell)
- **Reference:** A. Abdul Halim, N. Szita and F. Baganz, Journal of Biotechnology 168, 567-575 (2013), doi `10.1016/j.jbiotec.2013.09.001` (journal page = PDF page + 566). Lilly, Hornby and Crook (1966) and Toda (1975) are cited by the paper, not consulted.
- **Data:** Figs. 6, 7 and 8, DIGITISED (tier 4), and independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Abdul Halim, Szita and Baganz (2013) ran two enzymes, one at a time, on beads in a packed microtube, and found that the fitted Michaelis constant (the substrate concentration at half the maximum rate) of each falls when the flow is raised from `2` to `30 µL/min`: by about 48 <!-- claim: printed_GA --> and 94 <!-- claim: printed_ERY --> mM, read from their Fig. 8. They suggest a liquid film around the beads, which a faster flow makes thinner, and call for further investigation. This page computes that a film that lets through what the first enzyme converts raises the constant of the second, whose printed capacity (maximum rate per tube volume) is 46 <!-- claim: capacity_ratio --> times lower, by at most about 3 <!-- claim: same_ERY_bound --> mM in the same kind of bed. The slower reaction draws too little substrate through the film to lower the concentration behind it by much, so one such film cannot explain both falls. Their size is uncertain, as each constant is fitted to only four points, and their cause is not established.**

- **Conditions.** Same beads, tube and flows; both enzymes even over the same part of the tube; one substrate per rate; second film coefficient at least `0.5` times the first; no film at `30 µL/min`. Conversion alone requires a first film coefficient (times bead surface, per tube volume) of at least 0.0028 <!-- claim: bound_film --> 1/s at `2 µL/min`.
- **Other films.** Matched at `2 µL/min` to the first enzyme's constant and capacity, a film changes the second constant by 0.52 <!-- claim: matched_ERY_same --> to 1.04 <!-- claim: matched_ERY_half --> mM. A textbook film changes the two by at most 1.6 <!-- claim: scan_GA_max_value --> and 0.03 <!-- claim: scan_ERY_change_max --> mM (scanned beds).
- **Size of the falls.** The lines at `2` and `30 µL/min`, fitted again to the digitised points, do not resolve them: 48 <!-- claim: fall_GA --> ± 53 <!-- claim: fall_GA_half --> and 98 <!-- claim: fall_ERY --> ± 120 <!-- claim: fall_ERY_half --> mM (95 %). The 20 points exclude one constant with one capacity in plug flow (misfit 20.7 % <!-- claim: GA_one_rms --> and 43.8 % <!-- claim: ERY_one_rms -->; for the second, still 43.5 % <!-- claim: ERY_bound_film_rms --> with the best film the bound allows).
- **Another reading, not a cause.** One constant plus a fixed product offset fits at least about as well as a constant per flow rate (AICc difference -3.3 <!-- claim: GA_aicc_difference --> and -22.5 <!-- claim: ERY_aicc_difference -->). The offset would be 23 % <!-- claim: offset_share_GA_min --> to 66 % <!-- claim: offset_share_GA_max --> and 59 % <!-- claim: offset_share_ERY_min --> to 98 % <!-- claim: offset_share_ERY_max --> of the products at `30 µL/min`, with constants of 409 <!-- claim: offset_km_GA --> and 358 <!-- claim: offset_km_ERY --> mM, above all of Fig. 8. The paper reports no blank.
- **Conflicts in the paper.** Fig. 7 labels -ln(1-f) as ln(1-f). One transaminase point: `0.330 mM` (Fig. 6b), `0.362 mM` (Fig. 7b).
- **Limits.** Voidage and diffusivities are CHOSEN or scanned; the co-substrates are not in the model; points digitised; thresholds were set with the values known.

## Corrections

- 2026-12-24: said that a film "changes the constant of the second" enzyme by at most about `3 mM`. That bounds a rise only: behind the same film the methylbenzylamine in the feed, which the page's rate leaves out, would lower that constant at low flow.
- 2026-12-24: said "Voidage, diffusivities and co-substrate constants are CHOSEN or scanned". The co-substrates are not in the model.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the bed-and-bead model, the exact film integral, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
