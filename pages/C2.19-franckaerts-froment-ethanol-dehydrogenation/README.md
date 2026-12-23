# C2.19: Franckaerts and Froment (1964): ethanol dehydrogenation, and the gas constant behind a printed deviation of `15.8 %`

Franckaerts and Froment (1964) fit a dual-site rate equation to the dehydrogenation of ethanol to acetaldehyde over a copper-cobalt-chromia catalyst and summarise it in four Arrhenius equations, eq. (16). The paper prints no gas constant. The page tests which constant belongs to the printed lines and to the printed table of deviations, recalculates 29 printed conversions in a plug-flow reactor with pymrm, and restates the constants free of the gas constant.

- **Structures:** `S2` (steady plug flow in space time)
- **Reference:** J. Franckaerts and G. F. Froment, Chem. Eng. Sci. 19, 807-818 (1964), doi `10.1016/0009-2509(64)85092-2` (journal page = PDF page + 806). The conversions at 275 °C are printed in G. F. Froment, J. De Wilde and K. B. Bischoff, Chemical Reactor Analysis and Design, 3rd ed. (2011), problem `2.12`, pp. 146-147. The 1963 thesis with the full tables was not consulted.
- **Data:** PRINTED: Tables 1 to 6 and the Arrhenius lines of the paper, 29 conversions and one equilibrium constant of the book. DIGITISED: Figs. 2 to 7. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The paper prints a mean deviation of `15.8 %` between eq. (16) and the measured initial rates (Table 6), and about half of it is the gas constant, which the paper does not state. With `1.987 cal/(mol K)` all 11 <!-- claim: c1_closer --> printed Arrhenius lines miss their own tables by more than rounding allows and with `2.00` only 3 <!-- claim: c1_outside_line --> do, while Table 6 is matched with a constant smaller than `1.99` and not with `2.00` (closest: 1.980 <!-- claim: c15_best --> for eq. (16) as printed). With `2.00` in both places the mean deviation is 7.1 <!-- claim: c16_line_lo --> to 8.1 <!-- claim: c16_line_hi --> %, for three sets of rates that stand for the measured ones, which the paper only plots. The 29 conversions at `275 °C` then come out a fraction 0.0260 <!-- claim: low29_line --> low on average, against 0.0780 <!-- claim: low29_usual --> with `1.987`. The constants without a gas constant are E/R_g = 8155 <!-- claim: r6_k -->, 2945 <!-- claim: r6_K_A -->, 5535 <!-- claim: r6_K_R --> and 3425 <!-- claim: r6_K_S --> K for k, K_A, K_R and K_S.**

- **What weakens the reading of Table 6.** Its averaging rule is not printed: over the 18 readings tried the closest constant is 1.9792 <!-- claim: c17_min_R --> to 1.9869 <!-- claim: c17_max_R -->, so `1.98` is not singled out. Pure feeds are CHOSEN; with rebuilt mixed-feed rates added no constant matches well (closest 1.989 <!-- claim: mixed_R_lo --> to 1.996 <!-- claim: mixed_R_hi -->). At `2.00` a factor 0.841 <!-- claim: rival_fk_lo --> to 0.848 <!-- claim: rival_fk_hi --> on k, or a shift of -5.46 <!-- claim: rival_shift_lo --> to -5.20 <!-- claim: rival_shift_hi --> K, matches the table about as well. The second column (`21.8 %`) cannot be tested: the rates are not printed.
- **The conversions do not identify the gas constant.** With k free, `1.987` with k times 1.161 <!-- claim: free66_usual --> fits the 66 runs about as well as `2.00` with k times 1.040 <!-- claim: free66_line -->. The lines and Fig. 6 (1.9991 <!-- claim: c3_min --> to 2.0012 <!-- claim: c3_max -->, DIGITISED) fix the constant.
- **Limits of Table 1.** They follow when the covariance of the two regression coefficients is left out. With it the limits of k are 0.550 <!-- claim: cov_k_lo --> to 0.764 <!-- claim: cov_k_hi --> times the printed ones, those of K_A 1.190 <!-- claim: cov_KA_lo --> to 1.303 <!-- claim: cov_KA_hi --> times.
- **Two sites or three.** With all constants refitted, three sites have 1.348 <!-- claim: c13_ratio --> times the sum of squares of two on 66 conversions and 30 initial rates, but 1.113 <!-- claim: set_conv --> times on the conversions alone. Dissociated hydrogen is not excluded.
- **Misprints and conflicts in print.**
  - Table 3 (p. 814): F is printed as `1.126`, `2.247` and `4.840`; the printed t values require more at 3 <!-- claim: c12_count --> of 3 temperatures, so these are thousands.
  - Mixed feeds (p. 810): two of the four sum to `99.0` and `99.4` mole %. The head of Table 2 (p. 814) prints "(K_R ± K_S)". The text on Fig. 7 (p. 817) prints "1·4 and 10 atm" for 1, 4 and 10.
  - The azeotrope's `13.5` mole % water (p. 807) gives a ratio of `0.156`; eq. (3) prints `0.155`.
  - Book, problem `2.12`: row 3 prints `0.292`; the page uses `0.262` (book p. 136). Its Table 2.6.2-1 is headed `285 °C`, but the first row is the paper's Table 5 at `250 °C`.
- **Limits of the page.** Verdicts that use Figs. 2 to 7 rest on digitised points. The initial rates are slopes of the same conversion curves, so rates and conversions are not independent. K(T) is an empirical line for `225` to `285 °C`. At `285 °C` the recalculated conversions are lowest, a fraction -0.0849 <!-- claim: series_285 --> from the plotted ones.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate equation, closed form, the pymrm reactor, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (printed tables, digitised figures and check values, each with a provenance sidecar).
