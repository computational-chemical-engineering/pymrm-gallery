# C2.22: Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15

Todic and co-workers fitted a rate model of Fischer-Tropsch synthesis on a cobalt-rhenium catalyst that resolves the products by carbon number. The page rebuilds it from the printed constants, computes how much of the carbon lies above C15, where the printed sums for the CO and H₂ consumption stop, compares both sums with the measured consumption and with the paper's parity plot, and shows the effect in a stirred tank.

- **Structures:** `S11` (balance over the carbon number)
- **Reference:** B. Todic, T. Bhatelia, G. F. Froment, W. Ma, G. Jacobs, B. H. Davis and D. B. Bukur, Ind. Eng. Chem. Res. 52(2), 669-679 (2013), doi `10.1021/ie3028312`, and its Supporting Information. The papers cited there (Botes; Shi and Davis; Masuku et al.) were not consulted. The sum over all chains, the tail formula (the Anderson-Schulz-Flory tail at the limiting growth probability) and the tank balance are worked out on this page. A search for a published correction on 2026-12-24 (Crossref by DOI, one web search) found none.
- **Data:** Tables S1 (24 conditions) and S4 (constants) of the Supporting Information, transcribed (tier 3); Figs. 5a, 5b, 6 and 7, DIGITISED (tier 4), as cross-checks; formation enthalpies from the NIST WebBook; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Fischer-Tropsch synthesis builds hydrocarbon chains from CO and H₂, one carbon atom at a time. Todic et al. fitted a rate model for a cobalt-rhenium catalyst to the products with one to fifteen carbon atoms (C1 to C15), and, as the paper says, its sums for the CO and H₂ consumption leave the heavier products out. **With the printed constants, 62 % <!-- claim: share_min --> to 96 % <!-- claim: share_max --> of the carbon in the model's products lies above C15 at the 24 conditions of the experiments, so these sums miss most of the CO that the model consumes at the same temperature and pressures.** That heavy part is an extrapolation, and at 493 and 503 K it is larger than the measurements leave room for: at the three conditions whose product rates the paper draws, the model puts 66 % <!-- claim: share_fig6_min --> to 79 % <!-- claim: share_fig6_max --> of the carbon above C15, while the measurements, read from the figure, leave at most about 52 % <!-- claim: ceiling_min --> to 64 % <!-- claim: ceiling_max --> (at 478 K the difference is within the error of the carbon balance). Use the model for the distribution of C1 to C15, take the CO consumption from a measurement or from a rate fitted to it on the same catalyst and used inside the conditions of that fit, and count the difference as heavier products and by-products.

- **In a stirred tank** the printed sum gives 0.14 <!-- claim: tank_ratio_min --> to at most 0.7 <!-- claim: tank_ratio_max --> times the conversion that the sum over all chains gives.
- **The sum over all chains is no safe replacement.** It is 0.49 <!-- claim: full_min_all --> to 3.2 <!-- claim: full_max_all --> times the measured CO consumption when the balance of the catalyst sites counts all chains, and up to 11 <!-- claim: full_max_15 --> times when it stops at C15.
- **The share depends on the constants.** Its lowest value falls to 49 % <!-- claim: share_low_min --> with the growth constant lowered to follow the paper's curves, and to 34 % <!-- claim: refit_share_min --> with the constants refitted to the rates measured at three conditions.
- **The test at three conditions** counts all converted CO not found in C1 to C15 as hydrocarbon above C15. At 493 and 503 K the model's share exceeds that by at least 0.11 <!-- claim: ceiling_excess_min -->.
- **The paper's parity plot (Fig. 5b).** The paper says that it calculates the CO consumption with the sum to C15 (Eq. 31). The drawn values are larger than that sum with the printed constants; the cause is not established.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kinetics with both sums, the stirred tank, the pymrm route, the readings of the figures, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (two transcribed tables, five digitised figure files, formation enthalpies and the check values, each with a provenance sidecar).
