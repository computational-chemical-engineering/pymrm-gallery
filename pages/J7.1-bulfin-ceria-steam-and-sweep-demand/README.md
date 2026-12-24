# J7.1: Bulfin et al. (2015): how much steam and sweep gas a ceria cycle needs

A two-step ceria cycle makes hydrogen from steam with high-temperature heat: hot ceria (cerium oxide) gives off oxygen to nitrogen or a vacuum pump until a final oxygen pressure is reached, and ceria that is colder by the temperature swing takes oxygen from steam, here `95 %` of what pure steam can give it ("`95 %` of the oxidation").
Bulfin et al. (2015) calculate its efficiency from equilibrium alone, for a batch that has one composition at any time.
Its steam demand follows from the equilibrium ratio of hydrogen to steam, `exp(-G/RT)`: G is the free energy of the reaction at the oxidation temperature, R the gas constant and T an absolute temperature.
**Their efficiency curves follow from their equations if RT in the whole exponent of the hydrogen equilibrium is taken at the reduction temperature; taken at the oxidation temperature, as the equation is printed, the same batch needs 2.8 <!-- claim: c6_least --> to 8.5 <!-- claim: c6_most --> times as much steam (reduction at `1500 °C`, temperature swing `500 °C`, `95 %` of the oxidation, final oxygen pressure `1e-5` to `0.1 bar`).**
With the equation as printed and the paper's costs and heat recovery, the best cycle stops the oxidation earlier at the same swing, or has a larger swing at the same end of the oxidation, than the paper finds (reduction at `1400` to `1600 °C`); under the conditions of the bold sentence, steam that passes without mixing would save more than two thirds <!-- claim: saved_least --> of the steam.

- **Structures:** `S4` (a bed in time and place), `S5` (upwind convection, a spreading front), `S10` (the gas is an algebraic function of the ceria)
- **Reference:** B. Bulfin, F. Call, M. Lange, O. Lübben, C. Sattler, R. Pitz-Paal and I. V. Shvets, Energy & Fuels 29(2), 1001-1009 (2015), doi `10.1021/ef5019912`, with its Supporting Information (12 pages). Also read: S. Brendelberger, M. Roeb, M. Lange and C. Sattler, Solar Energy 122, 1011-1022 (2015), doi `10.1016/j.solener.2015.10.036`; B. Bulfin, Phys. Chem. Chem. Phys. 21, 2186-2195 (2019), doi `10.1039/C8CP07077F`; A. Lidor and B. Bulfin, Solar Compass 11, 100077 (2024), doi `10.1016/j.solcom.2024.100077`. Li et al. (2018), doi `10.1021/acs.energyfuels.8b02081`, is cited, not read.
- **Data:** calculated curves of the papers, no measurements: Supporting Information Figs. 1 to 5 from the vector paths, article Figs. 6 to 11 and Fig. 9 of the 2019 paper DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The conditions are those of the opening, unless stated otherwise.

**The curves.** Each of the four temperatures in the exponent can be that of the reduction or that of the oxidation. Of these 16 forms only the one in the opening follows all steam and CO2 curves; why they follow it is not established. The page lists other printed constants and signs that it uses in another form.

**The bed.** Ten stirred cells in series need 2.66 <!-- claim: saving_steam_10 --> times less steam and 2.08 <!-- claim: saving_N2_10 --> times less nitrogen than the batch (printed equation, `1e-3 bar`). The limit without mixing was known: Brendelberger et al. (2015), Bulfin (2019).

**The range.** The factor of the opening is 1.37 <!-- claim: r_a80_least --> to 4.91 <!-- claim: r_a80_most --> at `80 %` of the oxidation. At 679 <!-- claim: swing_sweep_printed --> °C, the best swing with nitrogen for the printed equation, it is 1.2 <!-- claim: r_sbest_least --> to 6.6 <!-- claim: r_sbest_most -->. Reaction rates, pressure drop and heat exchange between hot and cold ceria are left out.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cycle, demand functions for any oxygen carrier, the bed with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
