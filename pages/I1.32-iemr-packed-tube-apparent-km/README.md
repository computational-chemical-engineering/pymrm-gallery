# I1.32: Abdul Halim, Szita and Baganz (2013): one film cannot explain the apparent Km of two immobilised enzymes

A tube of `500 um` by `5 cm` is packed with agarose beads that carry an enzyme. The apparent Michaelis constants of two enzymes, fitted at five flow rates, fall as the flow rises. The paper suggests a liquid film around the beads and asks for further investigation. The page computes what a film does in the printed bed, for both enzymes, and compares other descriptions of the 40 digitised conversions.

- **Structures:** `S3`, `S8` (convection along the bed, a resolved bead in every axial cell)
- **Reference:** A. Abdul Halim, N. Szita and F. Baganz, Journal of Biotechnology 168, 567-575 (2013), doi `10.1016/j.jbiotec.2013.09.001` (journal page = PDF page + 566). Lilly, Hornby and Crook (1966) and Toda (1975) are cited by the paper, not consulted.
- **Data:** Figs. 6, 7 and 8, DIGITISED (tier 4), and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In a packed microreactor with immobilised enzymes, the apparent Michaelis constants of two enzymes fall as the flow rises from `2` to `30 µL/min`: by 47.9 <!-- claim: printed_GA --> mM for a transketolase and by 93.9 <!-- claim: printed_ERY --> mM for a transaminase. Abdul Halim, Szita and Baganz (2013) suggest a film of slow liquid around the beads and ask for further investigation. One such film cannot explain both: made thick enough to give the first enzyme its 47.9 <!-- claim: printed_GA --> mM, it gives the second, with 46 <!-- claim: capacity_ratio --> times less capacity in the same kind of bed, 0.4 <!-- claim: same_ERY_scaled --> mM. With a textbook film coefficient the changes are 0.2 <!-- claim: film_GA_change --> mM (at most 1.6 <!-- claim: scan_GA_max_value --> mM over the scanned beds) and at most 0.03 <!-- claim: scan_ERY_change_max --> mM. A constant amount of product in every sample, 0.73 <!-- claim: GA_offset --> and 0.07 <!-- claim: ERY_offset --> mM, describes the data about as well with one Michaelis constant per enzyme as a constant per flow rate does, but the paper reports no blank, and the cause is not established.**

- **Conditions.** The statement on one film assumes the same beads, tube and flow rates for both enzymes, film coefficients in the ratio of the diffusivities to the power 2/3 (ratios `1` and `0.5` are also run), and no film resistance at `30 µL/min`. It needs no Sherwood number. Over bead size, bead diffusivity and the largest capacity the second change is at most 1.0 <!-- claim: same_ERY_worst --> mM. The scan behind the textbook film takes the Michaelis constant of the second enzyme up to `140 mM`.
- **Where the first enzyme alone would allow a film.** At a Sherwood number of 0.023 <!-- claim: sh_needed_GA_min --> to 0.21 <!-- claim: sh_needed_GA_max -->, depending on bead and diffusivity. The second enzyme needs 0.0002 <!-- claim: sh_needed_ERY_min --> to 0.0013 <!-- claim: sh_needed_ERY_max -->.
- **Channelling.** A bypass can give the first enzyme its change, not both: the same bypass gives the second 0.17 <!-- claim: bypass_ERY_change --> mM.
- **Fits of the 40 points (a side result, no cause).** For the transketolase the offset and a constant per flow rate are not distinguished (AICc difference -3.3 <!-- claim: GA_aicc_difference -->); for the transaminase the offset has the lower AICc (-22.5 <!-- claim: ERY_aicc_difference -->). An extra time, or a capacity that rises with flow, does about as well. The Michaelis constant of the offset description is not determined.
- **Readings and conflicts in the paper.**
  - The abscissa of Fig. 7 (p. 573) is labelled ln(1-f) and holds -ln(1-f).
  - C/Q (p. 572) is a concentration when the capacity is multiplied by the tube volume.
  - The capacity is called nearly constant (p. 573). For the transaminase the lines give values that differ by a factor 2.1 <!-- claim: capacity_spread_ERY -->.
  - The transaminase point at `100 mM` and `2 µL/min` is `0.330 mM` in Fig. 6b and `0.362 mM` in Fig. 7b.
- **Limits.** Voidage, diffusivities and co-substrate constants are not printed and are CHOSEN or scanned. The fits rest on digitised points. All thresholds were set with the values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the bed-and-bead model, the exact film integral, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
