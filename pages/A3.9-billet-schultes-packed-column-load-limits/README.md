# A3.9: Billet and Schultes (1999): packed-column load limits as one film balance

Billet and Schultes (1999) give closed equations for the loading point, the flooding point, the holdup, the pressure drop and the mass transfer of packed columns, with six constants per packing. The page rebuilds the load equations from one laminar film with gas shear, solves that film on pymrm, and runs the method from the printed constants against the paper's own pressure drop and efficiency figures.

- **Structures:** `S3` (coupled balances with an algebraic constraint), `S10` (turning point)
- **Reference:** R. Billet and M. Schultes, Trans. IChemE 77 Part A (1999) 498-504, doi `10.1205/026387699526520` (journal page = PDF page + 497). The authors' earlier papers, cited there, were not consulted. The film balance is the page's own derivation, verified on the page.
- **Data:** Tables 2a and 2b (69 packings), Figs. 3 and 4 DIGITISED (tier 4), independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**One laminar film with gas shear on its surface returns the four load equations. Loading (Eqs. 11 and 31) is zero velocity at the film surface, as the paper says. The flooding velocity (Eq. 36) follows from the condition the paper names, zero velocity gradient at the packing, if the gas pressure gradient also acts on the film; it also follows from the turning point of the film with shear alone, the largest gas velocity at which the film still carries the liquid load down. The flooding holdup (Eq. 13) follows from the turning point; of the two conditions tested it is the only one that gives it, because a film without a gradient at the packing carries no liquid down, with or without the gas pressure gradient. The paper does not print its derivation, so the page does not say which route the authors took. With the printed constants the method gives the markers of Fig. 4 to a mean deviation of 0.090 <!-- claim: c12_in --> inside the liquid loads of Table 1 for the pressure drop and 0.157 <!-- claim: c12_out --> beyond them, and the flood ends of Fig. 3 within 0.022 <!-- claim: c14_dev -->.**

- **Near flooding, Eqs. 6 and 14 to 16 as printed do not return the calculated curves of Fig. 3.** The unprinted constants are fitted or read below the loading point. Up to `0.97` of the drawn flood end the largest calculated value is 1.70 <!-- claim: c15_peak_a -->, 1.72 <!-- claim: c15_peak_b --> and 1.52 <!-- claim: c15_peak_c --> times the largest drawn one in the three panels. Two one-number changes come closer. With the bracket of Eq. 16 on the liquid-side coefficient itself, not under the root, the ratios are 1.15 <!-- claim: c15_moved_a -->, 1.02 <!-- claim: c15_moved_b --> and 1.02 <!-- claim: c15_moved_c -->. With a coefficient of `7` for the printed `10.5` in Eq. 15 they are 1.21 <!-- claim: c15_rival_a -->, 1.22 <!-- claim: c15_rival_b --> and 1.09 <!-- claim: c15_rival_c -->. The largest values of the printed form lie at the end of the window, so its ratios depend on where the window ends. The comparison of the two changes also depends on the window, the few measured points near flooding do not decide, and which formula was meant cannot be told from the paper.
- **The two routes to Eq. 36 rest on different assumptions about the gas pressure gradient.** The named condition needs it on the film; the turning point gives Eq. 36 without it. With it on the film the turning point lies at 0.8645 <!-- claim: c6_min --> to 0.8827 <!-- claim: c6_max --> of the gas velocity of Eq. 36, at the same resistance coefficient, for water over the packings of Table 2. For water that is nearly a constant factor, which a fitted constant can absorb; for the most viscous liquid of Table 1 it is not.
- **Eq. 28 and the film give different pressure drops at flooding.** At `20 m3/(m2 h)` the median of Eq. 28 over the film's own value is 0.475 <!-- claim: c11_median_20 -->.
- **Misprints and conflicts in the paper.**
  - The flooding velocity equation (p. 503) has no number; the text calls it (36).
  - Eq. 20 (p. 500) refers to "Eq.(6)" for the interface, which is Eq. 9.
  - Table 2a (p. 501) lists a 50 mm Hiflow ring with `6815` pieces per m3 under Metal; its void fraction, C_S and C_Fl are those of the plastic row "50 hydr.", so it is probably the plastic ring. The page uses it as such.
  - Table 2b (p. 502), for regular packings, has the column head "Dumped Packings".
  - Fig. 3 (p. 502) prints column diameters of `0.3 mm` and `0.45 mm`, which must be m, and two axis labels that do not fit the grid.
  - Fig. 4 (p. 502) gives rounded geometry, `98 m2/m3` and `0.98`, for the ring that Table 2a lists with `97.6` and `0.985`.
- **Limits.** No fluid property is printed; those of the page are CHOSEN, and the verdicts are rerun at the alternatives. At a level of `700 Pa/m` Eq. 28 overstates the capacity at three of the high liquid loads by more than `5 %`; that verdict flips below a level of 514 <!-- claim: c13_flip --> Pa/m. Fig. 4 is not an independent test: the paper does not say whether its markers were used to fit the constants. The verdict thresholds were set after a planning calculation.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the film on pymrm, the printed equations, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Table 2, the digitised figures and the check values, each with a provenance sidecar).
