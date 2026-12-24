# C2.25: CO2 absorption into aqueous piperazine: a rate constant and the CO2 properties that belong to it

Bishnoi and Rochelle (2000) and Derks et al. (2006) measured the rate constant of CO2 with piperazine and reduced it with different diffusivities and solubilities of CO2. The page puts both constants, each with its own properties and with those of the other paper, through one formula for the enhancement factor (DeCoursey's, as Derks et al. use it), compares them with the 158 printed flux runs of Derks et al., and solves the film with the reversible reaction for the 40 °C series.

- **Structures:** `S3` (steady film boundary value problem)
- **Reference:** S. Bishnoi and G. T. Rochelle, Chem. Eng. Sci. 55, 5531-5543 (2000), doi `10.1016/S0009-2509(00)00182-2` (journal page = PDF page + 5530); P. W. J. Derks et al., Chem. Eng. Sci. 61, 6837-6854 (2006), doi `10.1016/j.ces.2006.07.009`, read from a university repository copy; the N2O and CO2 relations in water from Jassim et al. (2007), doi `10.1021/ie051104r`, p. 2827. Not consulted: Sun et al. (2005), DeCoursey (1974), Hogendoorn et al. (1997), Versteeg and van Swaaij (1988).
- **Data:** printed tables of both papers (tier 2) and independent check values, each with a provenance sidecar. No digitised point.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A rate constant for CO2 with piperazine is only meaningful together with the CO2 diffusivity and solubility it was derived with, because in the fast-reaction regime a measured flux fixes only a combination of the three; Derks et al. (2006) therefore compare the product of constant and diffusivity. This page gives the size of the effect on their measured fluxes into fresh piperazine solution, at `20 to 30 °C` and up to 36 <!-- claim: c5_ceiling_Pmax --> mbar CO2. There the constant of Bishnoi and Rochelle (2000), with the properties of water that they used, predicts the mean flux of every series within 9 <!-- claim: c4_max_dev --> %, but with the properties of the solution it is 10 <!-- claim: c5_BRmix_short_low --> % or more too low. At higher pressures the flux hardly depends on the constant, and with the water properties it is about 20 <!-- claim: c5_ceiling_water --> % too low, more than twice as far off as with those of the solution. At `40 °C` the published temperature dependence of both constants gives too much flux, and the reversibility of the reaction explains only a small part of that.**

- **Credit.** Comparing that product limits the influence of their estimated diffusivity (p. 6849). Derks et al. named reversibility as part of the cause at `40 °C` and called its influence marginal (p. 6846). New: the flux sizes and the film calculation.
- **Runs.** Their rule (p. 6845) keeps 110 <!-- claim: c4_n_runs --> of 158. Only the Bishnoi set is a prediction: the constant of Derks et al. was fitted to these runs, and with the water properties its series means are 1 <!-- claim: c5_DKmix_low --> to 16 <!-- claim: c5_DKmix_high --> % too high.
- **Limits.** The `10 %` gas-film bound of Bishnoi and Rochelle moves their set by up to 7.6 <!-- claim: c4_kg_shift --> points. With the gas-film coefficient `10 %` lower, the bound that Bishnoi and Rochelle state, both property pairs fit their constant equally well, so the runs do not say which properties are right.
- **`40 °C`.** Both sets are 11 <!-- claim: c6_BR --> and 14 <!-- claim: c6_DK --> % high. Reversibility raises the constant by 1.020 <!-- claim: c7_film --> in the film, 1.100 <!-- claim: c7_approximate --> by the route of Derks et al. (printed `104.1/95.3`), and removes 9 <!-- claim: c7_share_low_pct --> to 14 <!-- claim: c7_share_high_pct --> % of the excess (up to 25 <!-- claim: c7_share_halfK_pct --> % with half the equilibrium constant). The rest: cause not established.
- **Misprints.** Bishnoi, Table 5: power `-5` for `-4`; temperatures of the first two rows exchanged (Table 4: `24.2 °C` at `0.2 M`, `23.2 °C` at `0.6 M`). Derks: Eq. 19: double minus, `-13.808` (`-13.088` gives their Table 7); Table 7 `k_L` lacks `10^-5`; Tables 10 and 12 give `m³/(kmol s)` for `m³/(mol s)`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (film in pymrm, collocation route, reductions, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
