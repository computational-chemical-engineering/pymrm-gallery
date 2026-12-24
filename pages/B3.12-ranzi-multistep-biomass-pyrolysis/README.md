# B3.12: Ranzi, Debiagi and Frassoldati (2017): a biomass pyrolysis scheme with its missing products filled in

The 29-reaction scheme of Ranzi, Debiagi and Frassoldati (2017, "Note I") for the pyrolysis of cellulose, hemicellulose, lignin and extractives. The page checks the element balance of every printed reaction, completes the five rows that do not close, says how strong the evidence for each added term is, and compares the completed scheme with the yields and the calculated weight curves of the article that prints it.

- **Structures:** `S1` (batch sample, ordinary differential equations in time)
- **Reference:** E. Ranzi, P. E. A. Debiagi and A. Frassoldati, ACS Sustainable Chem. Eng. 5(4), 2867-2881 (2017), doi `10.1021/acssuschemeng.6b03096` (journal page = PDF page + 2866), with its Supporting Information. Added terms from the Supporting Information of Corbetta et al. (2014), Energy Fuels 28, 3884-3898, and of Debiagi et al. (2015), Energy Fuels 29, 6544-6555, and from the 2018 scheme (Debiagi et al., J. Anal. Appl. Pyrolysis 134, 326-335, not read) as reprinted in the report ORNL/TM-2021/2335.
- **Data:** reaction tables and Table 2, transcribed (tiers 2 and 3); calculated lines of Figs. 7, 8, 10, 12 and 14, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Do not type Table 1 of Ranzi, Debiagi and Frassoldati (2017), a reaction scheme for wood and straw heated without air, into a reactor model as printed: five of its 29 <!-- claim: closed_completed --> rows end in a bare plus sign and do not balance.** For pine heated at `80 K/min` to `700 °C` the printed rows lose 4.6 <!-- claim: lost_pine --> of `100 kg` without a warning, while the calculated yields in the article's Table 2 add up to more than 99 <!-- claim: table2_total_min --> kg: the loss is in the printed rows, not in the authors' yields. This page completes the rows with terms that the same group printed in other versions of the scheme and two small choices of its own; the completed scheme gives the residues that the article calculates for cellulose, hemicellulose and lignin to within `0.006` of the initial mass, where its curves are flat or fall slowly. It gives only 23 <!-- claim: cells_completed --> of the `52` product yields of Table 2 to the printed digit, and levoglucosan (the main sugar in the vapour) is not among them, so do not test a program on that table; no yield is compared with a measurement here. For new work take a version printed complete, such as the 2018 scheme reprinted in Table 9 of the report ORNL/TM-2021/2335, check that carbon, hydrogen and oxygen balance in every reaction, compare a reprint with its original, and name the version with every yield.

- **Evidence.** The article's curves or its Table 2 support the char added to reactions 9, 10 and 17 (the last two at the edge of the reading error) and both products added to reaction 14. The char added to reaction 2, `0.61`, stands in the 2014 and 2015 schemes, but Fig. 7 asks for 0.50 <!-- claim: fit_r2 --> and does not confirm it. This page chose `0.2` trapped hydrogen for reaction 2 and lowered the printed trapped CO2 of reaction 9 from `0.4` to `0.3`.
- **Pine.** The residue without ash is 16.5 <!-- claim: residue_printed_pine --> kg as printed, 20.3 <!-- claim: residue_pine --> kg completed and `19.6 kg` in Table 2 (row CHAR). Levoglucosan is 18.1 <!-- claim: lvg_pine --> kg here and `22.0 kg` in Table 2; cause not established.
- **The 2018 scheme** was read from the reprint only. The report's batch run does not follow from its Table 9: do not test on it.
- **Limits.** A closed balance proves neither rate constants nor yields. Gas constant, start temperature and hold are CHOSEN.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (schemes as data, element balances, the march solved by `pymrm.newton`, the LSODA route in moles, and the studies as functions of a reading for the break table), `test_model.py`, `data/` (tables, digitised lines and check values, each with a provenance sidecar). The status of the added terms stands in the column `status_2017` of `data/added-products.csv`.
