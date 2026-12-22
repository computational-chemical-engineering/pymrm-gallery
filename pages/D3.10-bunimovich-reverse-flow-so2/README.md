# D3.10: Reverse-flow SO2 oxidation (Bunimovich et al. 1995), the printed reverse rate constants and the catalyst that remembers

Bunimovich and co-workers (1995) model an SO2 oxidation bed with periodic flow reversal. The vanadium catalyst has its own dynamics: four surface intermediates and SO3 dissolved in the melt. The page rebuilds the model from the printed equations and Tables 1 and 2, checks the printed rate constants against the equilibrium constant, repairs the reverse constants from the paper's own steady-state profiles, and recomputes the seven model variants of Table 2 and the effect of inlet SO2 in Fig. 11. Every target is a computed result of the paper; nothing is compared with a measurement.

- **Structures:** `S4` (transient bed), `S10` (gas and quasi-steady catalyst states as algebraic rows), `S5` (convection without dispersion, moving fronts)
- **Reference:** G. A. Bunimovich, N. V. Vernikovskaya, V. O. Strots, B. S. Balzhinimaev and Yu. Sh. Matros, Chem. Eng. Sci. 50(4) 565-580 (1995), doi 10.1016/0009-2509(94)00443-U. The equilibrium constant is that of Froment, Bischoff and De Wilde (2011), p. 523.
- **Data:** Table 2 as printed; points of Figs. 3 to 6 and 11 to 13, DIGITISED; results of an independent program; stored cyclic states of `model.py`. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The rate constants of Table 1 imply an equilibrium constant 4.93 <!-- claim: kp_ratio_770K --> times the thermodynamic one at 497 C.** The ratio hardly depends on temperature (4.77 <!-- claim: kp_ratio_420C --> at 420 C, 5.10 <!-- claim: kp_ratio_600C --> at 600 C), so the constants at 770 K do not fit together, not the activation energies. Which constant is misprinted is not known.

- **Cost.** With 6 % SO2 and a 40 min cycle the printed constants miss Table 2 by 8.75 <!-- claim: c3_rms_X_value --> conversion points and 48.6 <!-- claim: c3_rms_T_value --> K (rms, 200 cells). The paper's own scatter, Table 2 against Fig. 11 for the same two runs, is 1.85 <!-- claim: scale_X --> points and 11 <!-- claim: scale_T --> K.
- **Repair.** Reverse constants from four digitised points of the steady-state profiles, 2.36 <!-- claim: step1_ratio -->, 3.06 <!-- claim: step2_ratio -->, 4.57 <!-- claim: step3_ratio --> and 2.43 <!-- claim: step4_ratio --> times larger, bring this to 1.25 <!-- claim: c2_rms_X_value --> points and 3.5 <!-- claim: c2_rms_T_value --> K. Against the same two runs in Fig. 11 the score is 3.00 <!-- claim: fig11_rms_X --> points and 12.8 <!-- claim: fig11_rms_T --> K, outside the scatter. The repair is not unique: one factor of 3.6 on all four reverse constants, fitted to Table 2, does as well.
- **Signs.** The five differences between variants in Table 2 have the paper's sign in 5 <!-- claim: c5_signs --> of 5 cases, but the printed constants give all five as well: the levels tell the sets apart, the signs do not.
- **Memory of the catalyst.** At a 40 min cycle the dynamic catalyst converts less than the quasi-steady one at 3 % SO2 (-6.29 <!-- claim: diff_3pct --> points) and slightly more at 9 % (0.41 <!-- claim: diff_9pct --> points on 200 cells, smaller than the grid error of that difference).
- **Not reproduced.** The change of sign at 6 % SO2 near a 40 min cycle, and the maximum temperature at 3 % SO2: 491 <!-- claim: tmax_3pct_dynamic --> C, where Fig. 11 shows 527 C.
- **Slips in print:** signs of the exchange terms in (11), (12), (17) and (19); the missing factor in (13); the double use of the symbol for porosity in Table 1; the unit attached to the wrong constant (p. 579); the caption of Fig. 3. The page lists them.

## Limits

The check values of the printed and balanced sets are met with tolerances that were widened after a miss (3 % in conversion, 3.5 % in Tmax). In exchange a grid series of the state with the largest miss is extrapolated to 86.0 <!-- claim: series_limit --> % conversion, within 0.5 points of the independent program. A planned limit of 1.2 % on Tmax at 200 cells is missed by 3 <!-- claim: fine_T_misses --> of 18 states. The heat capacity of Table 1 is read per bed volume because the front then sits at 0.283 <!-- claim: front_20min --> of the bed after 20 min, against 0.298 in Fig. 4(b).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate constants, closed forms, the bed and its cyclic state), `variant_sets.py` (writes `data/variant-sets.csv` and `data/convergence-series.csv`), `test_model.py`, `data/`.
