# C2.25: CO2 absorption into aqueous piperazine: a rate constant and the CO2 properties that belong to it

Bishnoi and Rochelle (2000) and Derks et al. (2006) measured the rate constant of CO2 with piperazine and reduced it with different diffusivities and solubilities of CO2. The page puts both constants, each with its own properties and with those of the other paper, through one film model, compares them with the 158 printed flux runs of Derks et al., and solves the film with the reversible reaction for the 40 °C series.

- **Structures:** `S3` (steady film boundary value problem)
- **Reference:** S. Bishnoi and G. T. Rochelle, Chem. Eng. Sci. 55, 5531-5543 (2000), doi `10.1016/S0009-2509(00)00182-2` (journal page = PDF page + 5530); P. W. J. Derks et al., Chem. Eng. Sci. 61, 6837-6854 (2006), doi `10.1016/j.ces.2006.07.009`, read from a university repository copy; the N2O and CO2 relations in water from Jassim et al. (2007), doi `10.1021/ie051104r`, p. 2827. Not consulted: Sun et al. (2005), DeCoursey (1974), Hogendoorn et al. (1997), Versteeg and van Swaaij (1988).
- **Data:** printed tables of both papers (tier 2) and independent check values, each with a provenance sidecar. No digitised point.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A rate constant for CO2 with piperazine belongs to the diffusivity and solubility of CO2 it was reduced with. Bishnoi and Rochelle (2000) give `53.7 m³/(mol s)` at `25 °C`, reduced with the CO2 properties of water; Derks et al. (2006) give `70`, with those of the solution. Each constant with its own properties gives the seven flux series of Derks et al. at `20 to 30 °C` within 9 <!-- claim: c4_max_dev --> % in the series mean, for the runs that pass their own selection rule. Mixed, the first constant with the solution properties falls 10 <!-- claim: c5_BRmix_short_low --> to 18 <!-- claim: c5_BRmix_short_high --> % short, and the second with those of water is 1 <!-- claim: c5_DKmix_low --> to 17 <!-- claim: c5_DKmix_high --> % too high. At `40 °C` both matched sets give 11 <!-- claim: c6_BR --> to 14 <!-- claim: c6_DK --> % more flux than was measured, and a film calculation says that reversibility of the reaction explains only a small part of that.**

- **Credit.** Derks et al. compare the product of rate constant and diffusivity for this reason (p. 6849). They saw the `40 °C` deviation, named reversibility as part of the cause, called its influence on the experiments marginal (p. 6846) and left the point out of their fit.
- **Limits.** Only the Bishnoi set is a prediction. Their `10 %` for the gas film moves it by up to 7.6 <!-- claim: c4_kg_shift --> points, so the runs do not say which properties are right. The second mix is not separated firmly: with a piperazine diffusivity `20 %` lower its rms is 6.8 <!-- claim: c5_rms_mix_dpz08 --> %, against 6.5 <!-- claim: c5_rms_BR_dpz08 --> % for the Bishnoi set, and on all runs, those near the ceiling included, it is 3.7 <!-- claim: c5_all_DKmix --> % against 8.5 <!-- claim: c5_all_BR --> %.
- **Reversibility at `40 °C`.** On the same 16 <!-- claim: c7_n_runs --> runs it raises the constant by a factor 1.020 <!-- claim: c7_film --> in the film and 1.100 <!-- claim: c7_approximate --> by the approximate route of Derks et al., who print `104.1/95.3`. The cause of the remaining excess is not established.
- **Misprints.** Bishnoi: the head of Table 5 has the power `-5` for `-4`. Derks: Eq. 19 has a double minus and `-13.808` (`-13.088` gives their Table 7); `k_L` in Table 7 lacks `10^-5`; Tables 10 and 12 give `m³/(kmol s)` for `m³/(mol s)`. Their Table 15 lists `59` for Bishnoi and Rochelle, who print `53.7`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (film in pymrm, collocation route, reductions, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
