# C2.22: Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15

Todic and co-workers fitted a rate model of Fischer-Tropsch synthesis on a cobalt-rhenium catalyst that resolves the products by carbon number. The page rebuilds it from the printed constants, computes how much of the carbon lies above C15, where the printed sums for the CO and H₂ consumption stop, compares both sums with the measured consumption and with the paper's parity plot, and shows the effect in a stirred tank.

- **Structures:** `S11` (balance over the carbon number)
- **Reference:** B. Todic, T. Bhatelia, G. F. Froment, W. Ma, G. Jacobs, B. H. Davis and D. B. Bukur, Ind. Eng. Chem. Res. 52(2), 669-679 (2013), doi `10.1021/ie3028312`, and its Supporting Information. The papers cited there (Botes; Shi and Davis; Masuku et al.) were not consulted. The sum over all chains, the tail formula (the Anderson-Schulz-Flory tail at the limiting growth probability) and the tank balance are worked out on this page. A search for a published correction on 2026-12-24 (Crossref by DOI, one web search) found none.
- **Data:** Tables S1 (24 conditions) and S4 (constants) of the Supporting Information, transcribed (tier 3); Figs. 5a, 5b, 6 and 7, DIGITISED (tier 4), as cross-checks; formation enthalpies from the NIST WebBook; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Fischer-Tropsch synthesis builds hydrocarbon chains from CO and H₂, one carbon atom at a time. Todic et al. fitted a rate model for a cobalt-rhenium catalyst to the products with one to fifteen carbon atoms (C1 to C15), and, as the paper says, its sums for the CO and H₂ consumption leave the heavier products out. **With the printed constants, 62 % <!-- claim: share_min --> to 96 % <!-- claim: share_max --> of the carbon in the model's products lies above C15 at the 24 conditions of the experiments, so these sums miss most of the CO that the model consumes at the same temperature and pressures.** That part is an extrapolation, larger than the measurements leave room for at two of the three conditions whose product rates the paper draws: the model puts 75 % <!-- claim: share_fig6_493 --> (493 K) and 79 % <!-- claim: share_fig6_max --> (503 K) of the carbon above C15, the measurements, read from the figure, at most about 64 % <!-- claim: ceiling_max --> and 52 % <!-- claim: ceiling_min --> (at 478 K the difference is within the error of the carbon balance). Use the model for the distribution of C1 to C15, take the CO consumption from a measurement or a rate fitted to it on the same catalyst, inside the conditions of that fit, and count the difference as heavier products, by-products and error.

- **In a stirred tank** the printed sum gives 0.14 <!-- claim: tank_ratio_min --> to at most 0.7 <!-- claim: tank_ratio_max --> times the conversion of the sum over all chains, with the printed or the lowered growth constant.
- **The sum over all chains is no safe replacement.** It is 0.49 <!-- claim: full_min_all --> to 3.2 <!-- claim: full_max_all --> times the measured CO consumption when the balance of the catalyst sites counts all chains, and up to 11 <!-- claim: full_max_15 --> times when it stops at C15.
- **The share depends on the constants.** Its lowest value falls to 49 % <!-- claim: share_low_min --> with the growth constant lowered to follow the paper's curves, and to 34 % <!-- claim: refit_share_min --> with the constants refitted to the rates measured at three conditions.
- **The test** at 493 and 503 K counts all converted CO not found in C1 to C15 as hydrocarbon above C15; the model's share is higher by at least 0.11 <!-- claim: ceiling_excess_min -->, or 0.08 <!-- claim: ceiling_excess_closure_min --> if the converted CO is low by 5 % of the CO fed.
- **The paper's parity plot (Fig. 5b).** The paper says that it calculates the CO consumption with the sum to C15 (Eq. 31). The drawn values are larger than that sum with the printed constants; why is not established.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kinetics with both sums, the stirred tank, the pymrm route, the readings of the figures, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (two transcribed tables, five digitised figure files, formation enthalpies and the check values, each with a provenance sidecar).
