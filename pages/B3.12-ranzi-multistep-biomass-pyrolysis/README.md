# B3.12: Ranzi, Debiagi and Frassoldati (2017): a biomass pyrolysis scheme with its missing products filled in

The 29-reaction scheme of Ranzi, Debiagi and Frassoldati (2017, "Note I") for the pyrolysis of cellulose, hemicellulose, lignin and extractives. The page checks the element balance of every printed reaction, completes the five rows that do not close, says how strong the evidence for each added term is, and compares the completed scheme with the yields and the calculated weight curves of the article that prints it.

- **Structures:** `S1` (batch sample, ordinary differential equations in time)
- **Reference:** E. Ranzi, P. E. A. Debiagi and A. Frassoldati, ACS Sustainable Chem. Eng. 5(4), 2867-2881 (2017), doi `10.1021/acssuschemeng.6b03096` (journal page = PDF page + 2866), with its Supporting Information. Added terms from the Supporting Information of Corbetta et al. (2014), Energy Fuels 28, 3884-3898, and of Debiagi et al. (2015), Energy Fuels 29, 6544-6555, and from the 2018 scheme (Debiagi et al., J. Anal. Appl. Pyrolysis 134, 326-335, not read) as reprinted in the report ORNL/TM-2021/2335.
- **Data:** reaction tables and Table 2, transcribed (tiers 2 and 3); calculated lines of Figs. 7, 8, 10, 12 and 14, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Do not type Table 1 of Ranzi, Debiagi and Frassoldati (2017), a reaction scheme for wood and straw heated without air, into a reactor model as it is printed: five of its 29 <!-- claim: closed_completed --> rows end in a bare plus sign and do not balance.** For pine heated at `80 K/min` to `700 °C` the printed rows lose 4.6 <!-- claim: lost_pine --> of `100 kg` without a warning, while the calculated yields in the article's Table 2 add up to more than 99 <!-- claim: table2_total_min --> kg: the loss is in the printed rows, not in the yields that the authors give. This page completes the rows with terms that the same group printed in other versions of the scheme and with two small choices of its own; the completed scheme returns the residue that the article calculates for cellulose, hemicellulose and lignin to within `0.006` of the initial mass, on the flat parts of its curves. The levoglucosan (the main sugar in the vapour) of Table 2 does not return with the constants of Table 1, so do not test a program on it; no yield is compared with a measurement here. For new work take a version that is printed complete, such as the 2018 scheme reprinted in Table 9 of the report ORNL/TM-2021/2335, check that carbon, hydrogen and oxygen balance in every reaction, and name the version with every yield.

- **Evidence for the open rows (2, 9, 10, 14, 17).** Supported by the article's curves or Table 2: the terms added to 14 and the char of 9, 10 and 17 (10 and 17 at the edge of the reading error). Printed elsewhere, not confirmed: `0.61` char in reaction 2, for which Fig. 7 asks 0.50 <!-- claim: fit_r2 -->. Choices of this page: `0.2` trapped hydrogen added to 2, and the printed trapped CO2 of 9 lowered from `0.4` to `0.3`.
- **Residue of the pine, without ash.** Printed rows 16.5 <!-- claim: residue_printed_pine --> kg, completed scheme 20.3 <!-- claim: residue_pine --> kg, 3.8 <!-- claim: gap_pine --> kg more; Table 2 `19.6 kg`.
- **Levoglucosan of the pine.** Table 1 gives 18.1 <!-- claim: lvg_pine --> kg, Table 2 prints `22.0 kg`, and the 2018 scheme as reprinted by ORNL gives 19.4 <!-- claim: lvg18_pine --> kg. With two rate constants of 2015, levoglucosan and hydroxymethylfurfural return in 4 <!-- claim: branch_inside_k23 --> of `4` cells (3 <!-- claim: branch_inside_k23_R2 --> with `R = 2.0`); this does not show how Table 2 was made.
- **Limits.** Closing balances say nothing about the yields. Gas constant, start temperature and hold are CHOSEN.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (schemes as data, element balances, the march solved by `pymrm.newton`, the LSODA route in moles, and the studies as functions of a reading for the break table), `test_model.py`, `data/` (tables, digitised lines and check values, each with a provenance sidecar). The status of the added terms stands in the column `status_2017` of `data/added-products.csv`.
