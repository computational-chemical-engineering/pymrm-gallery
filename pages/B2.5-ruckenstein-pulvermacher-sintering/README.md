# B2.5: Ruckenstein and Pulvermacher (1973): what the order of metal area loss tells about sintering

Metal crystallites migrate over a catalyst support, merge on contact and lose area as dS/dt = -K S^n. Ruckenstein and Pulvermacher (1973) read from the order n whether migration or merging is slow. The page solves their size balance for equal, spread and two-mode fresh catalysts, with either step slow and with both, and asks what the order can tell.

- **Structures:** `S11` (population balance), `S4` (surface diffusion around one crystallite)
- **Reference:** E. Ruckenstein and B. Pulvermacher, AIChE J. 19(2), 356-364 (1973), doi `10.1002/aic.690190222` (journal page = PDF page + 355)
- **Data:** Figs. 1 to 4, DIGITISED (tier 6): computed curves of the paper, not measurements; one table of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When the metal crystallites of a catalyst migrate over the support and merge, a high order n of the area loss (dS/dt = -K S^n, S the metal area) does not show that migration is the slow step; a low order does show that slow merging held a large part of the resistance at the start.** In the model of Ruckenstein and Pulvermacher (1973), fitted over a `2.5`-fold loss of area, n is 1.98 <!-- claim: merging_low --> to 3.14 <!-- claim: merging_high --> when the merging of two touching crystallites is the only slow step (merging control) and 3.90 <!-- claim: diffusion_low --> to 8.06 <!-- claim: diffusion_high --> when migration is (diffusion control), for fresh crystallites from equal sizes up to a log-normal spread (geometric standard deviation of the diameter) of `2`. Between these limits lies a third case: equal crystallites for which merging holds 86 % <!-- claim: c22_share_start --> of the fresh resistance also give 3.9 <!-- claim: c20_order_S --> to 4.0 <!-- claim: c20_order_t -->, the order of diffusion control with a diffusion coefficient D that does not depend on size, and their area curve differs from the one of that case by less than 1 % <!-- claim: c21_curve_gap -->. The reason is growth: larger crystallites migrate more slowly and touch over a longer perimeter, so the control passes from merging to diffusion during the run. Nor does the order give the size law of D: D ~ 1/r² alone gives 5.71 <!-- claim: d2_low --> to 8.06 <!-- claim: diffusion_high -->.

- **Conditions.** The five rate laws of the paper, one fresh size mode, a merging rate constant that does not fall with size, and for the mixed case D ~ 1/r², a constant merging rate and a time group of `1e8` (the constants of Fig. 1). A merging constant that falls as 1/r gives the balance of diffusion control with constant D: order 3.92 <!-- claim: c31_falling_merging -->.
- **How large "a large part" is.** An order of 3.14 <!-- claim: merging_high --> needs a fresh merging share of 86 % <!-- claim: c24_low_order_constant --> with a constant merging rate and 56 % <!-- claim: c24_low_order_share --> with one that grows as in the paper, both at a time group of `1e8`; at `1e2` the growing rate needs 42 % <!-- claim: c24_low_order_share_1e2 -->. These are the smallest shares found, for constant or falling D. After the `2.5`-fold loss merging then holds 17 % <!-- claim: c24_low_order_end --> (growing rate, `1e8`).
- **The short time is not always short.** At a spread of `2` the local order comes within `0.5` of its similarity value only when 42 % <!-- claim: c7_area_case1 --> (D ~ 1/r²), 49 % <!-- claim: c7_area_case2 --> (D ~ 1/r) or 65 % <!-- claim: c7_area_case3 --> (D constant) of the area is left.
- **A coarse second mode** with `40 %` of the fresh area, 12 <!-- claim: c10_ratio_S --> to 13 <!-- claim: c10_ratio_t --> times larger, lifts the order of merging control to that of diffusion control. At a ratio of `14` it holds 90 % <!-- claim: c10_metal --> of the metal.
- **Credit.** The paper itself derives n = 4 - 3m (Eq. 32a, p. 363), states that the fresh distribution is forgotten "after a short time" (p. 363), names when each control holds (p. 359) and says that it solves the limiting cases only (p. 360).
- **Misprints, none used.** The bracket in Eq. 9 and T1-2 is negative; its magnitude is right. T1-1 has a superfluous second integral. T1-4 (all p. 358, Eq. 9 on p. 359) should read 4πD/ln(Tβ) at leading order, with the printed β.
- **Limits.** The spreads are CHOSEN: no measured size distribution or area curve was at hand, so the page says nothing about the mechanism of any real catalyst. Growth by single atoms is not in the model. The experiments that the paper quotes were not read.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (capture rate, rate constants, the two size balances, the fit, the closed forms), `test_model.py`, `data/` (digitised figures and a table of check values, each with a provenance sidecar).
