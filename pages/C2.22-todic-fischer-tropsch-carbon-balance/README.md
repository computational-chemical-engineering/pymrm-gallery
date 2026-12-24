# C2.22: Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15

Todic and co-workers fitted a rate model of Fischer-Tropsch synthesis on a cobalt-rhenium catalyst that resolves the products by carbon number. The page rebuilds it from the printed constants, computes how much of the carbon lies above C15, where the printed sums for the CO and H₂ consumption stop, compares both sums with the measured consumption and with the paper's parity plot, and shows the effect in a stirred tank.

- **Structures:** `S11` (balance over the carbon number)
- **Reference:** B. Todic, T. Bhatelia, G. F. Froment, W. Ma, G. Jacobs, B. H. Davis and D. B. Bukur, Ind. Eng. Chem. Res. 52(2), 669-679 (2013), doi `10.1021/ie3028312`, and its Supporting Information. The papers cited there (Botes; Shi and Davis; Masuku et al.) were not consulted. The sum over all chains, the tail formula and the tank balance are worked out on this page. A search for a published correction on 2026-12-24 (Crossref by DOI, one web search) found none.
- **Data:** Tables S1 (24 conditions) and S4 (constants) of the Supporting Information, transcribed (tier 3); Figs. 5a, 5b, 6 and 7, DIGITISED (tier 4), as cross-checks; formation enthalpies from the NIST WebBook; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Conditions: the paper's cobalt-rhenium catalyst, 478 to 503 K, `1.5` and `2.5 MPa`, a feed with `1.4` or `2.1` mol H₂ per mol CO, and, chosen by this page, one mol of water in the gas per mol of CO converted.

**With the constants printed for this Fischer-Tropsch model, 62 % <!-- claim: share_min --> to 96 % <!-- claim: share_max --> of the carbon in the model's products lies above C15 at the 24 conditions of the experiments, so the printed sums for CO and H₂ consumption, which stop at C15, are not the consumption that the model implies.** The paper says that its sums leave these products out, but not how much they are. The share is an extrapolation of a fit to C1 to C15 and depends on the constants: it is 49 % <!-- claim: share_low_min --> to 93 % <!-- claim: share_low_max --> when the growth constant is lowered to follow the slope of the paper's own curves. Do not use the sum over all chains untested either: it gives 0.48 <!-- claim: full_min_all --> to 3.2 <!-- claim: full_max_all --> times the measured CO consumption, and up to 11 <!-- claim: full_max_15 --> times when the *site balance* (the count of free and occupied places on the catalyst, whose upper limit is not printed) also stops at C15. Use the model for the distribution of C1 to C15, and take the CO consumption from a measurement or a rate fitted to it.

- **Constants decide the share.** A refit of the constants behind the growth probability to the measured points of Fig. 6 (three conditions, feed ratio `2.1`) gives 0.34 <!-- claim: refit_share_min --> to 0.88 <!-- claim: refit_share_max -->. The measured C1 to C15 rates do not fix it.
- **Measured carbon.** At the three conditions of Fig. 6 the carbon measured in C1 to C15 is 0.36 <!-- claim: measured_share_min --> to 0.48 <!-- claim: measured_share_max --> of the converted CO. That is no measurement of the products above C15: if the measured slope from C10 to C15 went on, they would hold only 0.15 <!-- claim: tail_data_min --> to 0.32 <!-- claim: tail_data_max --> of the hydrocarbon carbon.
- **Stirred tank.** The sum to C15 gives at most 0.7 <!-- claim: tank_ratio_max --> of the conversion, and at most 0.7 <!-- claim: tank_heat_max --> of the heat release, that the sum over all chains gives, for both site limits and both values of the growth constant.
- **The paper's own judgement.** It names the missing products above C15 as one of three reasons for larger errors in Fig. 5b and calls the estimates "still within a reasonable error range" (p. 676). Of the values as plotted, 14 <!-- claim: fig5b_inside_CO --> of 24 for CO and 14 <!-- claim: fig5b_inside_H2 --> of 24 for H₂ lie inside its `±30 %` lines.
- **Inconsistencies in the source** (which side is meant is not decided).
  - Eqs. 31 and 32 against Fig. 5b: the calculated CO consumption drawn there is at least 1.5 <!-- claim: fig5b_ratio_min --> times the C1 to C15 carbon of the curves of Fig. 6 (three conditions), and at least 1.3 <!-- claim: fig5b_short_min --> times the printed sum with Table S4 (24 conditions).
  - Table S4 against Figs. 6 and 7: the drawn slope needs 0.786 <!-- claim: slope_factor_478 --> times the printed growth constant at 478 K. The table gives a growth probability of 0.942 <!-- claim: alpha15 --> at C15, where Fig. 7a is labelled "0.8 - 0.93".
  - Eq. 10 has a factor P_H2 that Eqs. 13, 15, 18 and 20 and Eq. S.2 do not have.
  - The caption of Fig. 5 says "C5+", its legend and the text C5 to C15.
- **Not printed, and it matters.** The upper limit of the site balance sets the level of every rate. With 15, Table S4 describes the measured rates of Fig. 6 with a mean deviation of 0.211 <!-- claim: dev_s4 -->, the drawn curves with 0.208 <!-- claim: dev_drawn -->; with all chains it does worse.
- **Limits.** One catalyst, three temperatures, two feed ratios. A power law fitted to the measured CO consumption predicts each left-out condition to 0.79 <!-- claim: law_min --> to 1.25 <!-- claim: law_max --> times its value, but as low as 0.10 <!-- claim: law_group_min --> times when a whole feed ratio is left out: a fitted rate also holds only inside its range.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kinetics with both sums, the stirred tank, the pymrm route, the readings of the figures, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (two transcribed tables, five digitised figure files, formation enthalpies and the check values, each with a provenance sidecar).
