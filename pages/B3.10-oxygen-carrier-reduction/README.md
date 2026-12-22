# B3.10: Oxygen-carrier reduction kinetics and the fuel-reactor inventory (Abad et al. 2007)

Abad et al. (2007) measured the reduction of a copper, an iron and a nickel oxygen carrier with H2 and CO, fitted shrinking-core grain kinetics, and turned them into the carrier inventory of a chemical-looping fuel reactor. The page recomputes the printed reactivities and inventories with the rounding of every printed input, shows what the last part of the fuel conversion costs and which conversion each printed number belongs to, and resolves the porous carrier particle with pymrm to size the neglect of pore diffusion.

- **Structures:** `S3` (diffusion and reaction in a porous particle), `S12` (shrinking grain cores)
- **Reference:** A. Abad, F. García-Labiano, L. F. de Diego, P. Gayán and J. Adánez, Energy & Fuels 21(4), 1843-1853 (2007), doi `10.1021/ef070025k` (journal page = PDF page + 1842). The works it cites were not consulted. The formulas for the mean concentration and the characteristic reactivity are derived on the page; the resolved particle is the page's extension.
- **Data:** Tables 1 to 4 of the paper, transcribed as printed (tier 2), and independent check values. Each file has a provenance sidecar. No figure is digitised.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**From the reactivities of Table 3, 8 <!-- claim: c4_count --> of the 8 copper and iron inventories of Table 4 return within the rounding of the printed inputs at the stated gas conversion of `0.995`. In the paper's reactor (gas in plug flow, no resistance between bubbles and emulsion), going from `0.995` to `0.999` costs these carriers 6.5 % <!-- claim: c6_cost_min --> (order `0.6`, H2 on copper) to 30.4 % <!-- claim: c6_cost_max --> (first order, CO on iron) more material. The six mean concentrations of Table 4 and the ranges in the text belong to `0.999`, which the paper does not print and the page infers; putting those means into Eq. 14 at `0.995` gives 1.060 <!-- claim: c6_eq14_CuH2 --> to 1.295 <!-- claim: c6_eq14_FeCO --> times the carrier that conversion needs. The paper prints no tortuosity; without a gas film, a `5 %` effect of size between `90` and `250 um` needs a tortuosity factor of 4.01 <!-- claim: tstar_Fe_CO --> (CO on iron) or 4.51 <!-- claim: tstar_Cu_CO --> (CO on copper) with cylindrical pores and Knudsen diffusion (CHOSEN), and 2.24 <!-- claim: r6_lowest --> (CO on nickel) with three less favourable readings combined.**

- **Reactivities.** 12 <!-- claim: c1_count --> of the 12 printed values return from the printed rate constants. The rate order of the mixture tests c1 to c3 returns for the three carriers, with copper at `1073 K`.
- **Which conversion.** The printed means allow a gas slip shared by all six between 0.000994 <!-- claim: c3_common_lo --> and 0.001043 <!-- claim: c3_common_hi -->; note a of the table means `0.005` (copper, iron) and `0.02` (nickel). At `0.999` the number of returned copper and iron inventories is 0 <!-- claim: c4_count_alt -->.
- **Nickel.** With the equilibrium term of Eq. 5 the CO entries return and the H2 entries do not; without it the reverse holds. Written as `(C - Ceq)^n`, which the paper does not print, the term returns 4 <!-- claim: c7_pow_count --> of the 4 entries. Of the syngas numbers, 6 <!-- claim: c8_count --> of 7 return; `49 kg/MW` for nickel without the water-gas shift comes out as 54.2 <!-- claim: syn_Ni -->. None of the four readings of the equilibrium term that the page scores returns all the nickel syngas numbers.
- **Slips in the printed text.** The text on p. 1851 calls the inventory table "Table 3"; it is Table 4. The caption of Fig. 6 gives `1223 K` for all panels, while the text and Table 2 give `1073 K` for copper.

## Limits

Comparing Table 3 with Table 4 tests the paper against itself, not the kinetics against experiment. The heats of combustion are CHOSEN (the paper prints only that of the syngas). The oxygen capacity and the reaction orders are taken as exact. The paper prints no tortuosity and no conditions for its particle-size test, so the critical tortuosities are limits, not a proof that diffusion is negligible; with molecular diffusion in series, `5 %` fuel and the uptake from the grain density together the lowest is 2.24 <!-- claim: r6_lowest -->, for CO on nickel; a gas film is left out, as in the paper. The paper calls its inventories preliminary, and they contain no resistance between bubbles and emulsion. The copper kinetics at `1223 K` extrapolate from `1073 K`, as in the paper. Reduction only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (kinetics and inventories as closed forms and quadratures, the particle built with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the four tables and the check values, each with a provenance sidecar), `meta.yaml`. `agreement.json` is written by the notebook.
