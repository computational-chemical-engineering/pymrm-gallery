# B2.6: A poison front in a catalyst pellet: can it replace a second type of site?

Markoš, Brunovská and Ilavský (1987) fitted uniform poisoning, a poisoned shell and uniform poisoning of two types of sites to the hydrogenation of benzene on nickel poisoned by thiophene, and kept the last. They reject the shell for these pellets themselves (p. 388) and sketch the case between the limits (Fig. 1b, p. 376) without computing it. The page computes it: one pellet model with one type of sites resolves the front, holds both limits, lets benzene diffuse, and is scored in the paper's stirred reactor on the digitised exit curves.

- **Structures:** `S12`, `S3`
- **Reference:** J. Markoš, A. Brunovská and J. Ilavský, Chemical Papers 41(3), 375-393 (1987); no DOI printed. Wheeler and Robell (1969) is cited by the paper, not consulted. The resolved pellet and its reduction are the page's own.
- **Data:** Figs. 2 to 6, DIGITISED (tier 4), and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**With the rate constants of the main reaction and the capacity held at their printed values, a pellet with one type of sites and a front of any sharpness has a squared misfit whose lowest ratio to the authors' two-type model is 4.4710 <!-- claim: c12_b_413 --> (`413 K`) and 2.7259 <!-- claim: c12_b_346 --> (`346 K`), for a diffusivity ratio of `0.3` to `3`; from `0.03` the lowest ratio is 2.2313 <!-- claim: c12_wide_b_346 -->. That verdict rests on the printed rate constant: multiplied by 0.30806 <!-- claim: free_kw_factor_413 --> and 0.62242 <!-- claim: free_kw_factor_346 -->, uniform poisoning of one type, with no front, scores 0.97996 <!-- claim: free_kw_b_413 --> and 1.3173 <!-- claim: free_kw_b_346 --> times the printed two-type model, and 1.2216 <!-- claim: free_kw_both_b_413 --> and 1.6472 <!-- claim: free_kw_both_b_346 --> times that model with its rate constant freed too.**

- **Limits of the two simple laws.** For a sphere the uniform law is within `0.05` of the poisoned fraction below a poison modulus of 1.7989 <!-- claim: c4_phi -->, the sharp shell from a modulus of 33.097 <!-- claim: c5_phi -->.
- **The printed shell constants** give a front up to 11.012 <!-- claim: c8_front_max --> pellet radii thick, so that model is a shrinking core with its resistance at the core surface.
- **Misprints in the paper.**
  - Fig. 3 (p. 388): the panels are exchanged against the caption. With the panels exchanged the adsorbed amounts are 0.51886 <!-- claim: c11_aj_413 --> and 0.45254 <!-- claim: c11_aj_346 --> mol/kg, against `0.513` and `0.449` in Table 2.
  - Signs: the uptake term in (44), (45) and (47), the missing minus sign in (26) and the missing derivative in (33).
- **Scope.** The one-type family is refitted to each run, the two-type constants were fitted by the authors to all runs together. Two of the five runs have exit curves. The page does not show that two types of sites exist, nor that the poisoning was uniform.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the resolved pellet, the reactor, the three printed models and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
