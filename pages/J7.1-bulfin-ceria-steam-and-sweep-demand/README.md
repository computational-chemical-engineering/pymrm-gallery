# J7.1: Bulfin et al. (2015): how much steam and sweep gas a ceria cycle needs

A two-step ceria cycle makes hydrogen from steam with high-temperature heat.
Hot ceria (cerium oxide) gives off oxygen, which nitrogen or a vacuum pump carries away until the final oxygen pressure is reached; ceria that is cooler by the temperature swing then takes oxygen from steam and leaves hydrogen, and "`95 %` of the oxidation" means that it has taken back `95 %` of the oxygen that it can take from pure steam.
Bulfin et al. (2015) calculate the efficiency from equilibrium alone, without rates, for a batch of ceria that has one composition at any time.
**Their efficiency curves follow from their equations if RT in the whole exponent of the hydrogen equilibrium is taken at the reduction temperature; taken at the oxidation temperature, as the equation is printed, the same batch needs 2.8 <!-- claim: c6_least --> to 8.5 <!-- claim: c6_most --> times as much steam (`1500 °C`, temperature swing `500 °C`, `95 %` of the oxidation, final oxygen pressure `1e-5` to `0.1 bar`).**
With the equation as printed, the best cycle stops the oxidation earlier, or has a larger temperature swing, than the paper finds, and under the conditions above steam that passes the ceria without mixing would save more than two thirds <!-- claim: saved_least --> of it.

- **Structures:** `S4` (a bed in time and place), `S5` (upwind convection, a spreading front), `S10` (the gas is an algebraic function of the ceria)
- **Reference:** B. Bulfin, F. Call, M. Lange, O. Lübben, C. Sattler, R. Pitz-Paal and I. V. Shvets, Energy & Fuels 29(2), 1001-1009 (2015), doi `10.1021/ef5019912`, with its Supporting Information (12 pages). Also read: S. Brendelberger, M. Roeb, M. Lange and C. Sattler, Solar Energy 122, 1011-1022 (2015), doi `10.1016/j.solener.2015.10.036`; B. Bulfin, Phys. Chem. Chem. Phys. 21, 2186-2195 (2019), doi `10.1039/C8CP07077F`; A. Lidor and B. Bulfin, Solar Compass 11, 100077 (2024), doi `10.1016/j.solcom.2024.100077`. Li et al. (2018), doi `10.1021/acs.energyfuels.8b02081`, is cited, not read.
- **Data:** calculated curves of the papers, no measurements: Supporting Information Figs. 1 to 5 from the vector paths, article Figs. 6 to 11 and Fig. 9 of the 2019 paper DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

*Words.* Of 16 ways to put the two temperatures into the exponent, scored on the steam and CO2 curves, this is the one that the curves follow; why they follow it is not established.

- **Heat of the steam.** At `1500 °C`, a swing of `500 °C` and nitrogen at `10^-2.3 bar` the steam takes 63.6 <!-- claim: steam_heat_printed --> kJ per mole of ceria as printed, 10.4 <!-- claim: steam_heat_drawn --> kJ in the form that the curves follow. Best efficiency with nitrogen: 0.0264 <!-- claim: c7_sweep_printed_500 --> and 0.0430 <!-- claim: c7_sweep_drawn_500 -->.
- **Best swing, printed equation**, `1500 °C`: 679 <!-- claim: swing_sweep_printed --> °C with nitrogen, 634 <!-- claim: swing_pump_printed --> °C with a pump (efficiency 0.0394 <!-- claim: c7_sweep_printed_best --> and 0.0664 <!-- claim: c7_pump_printed_best -->).
- **Mixing.** Ten stirred cells in series need 2.66 <!-- claim: saving_steam_10 --> times less steam and 2.08 <!-- claim: saving_N2_10 --> times less nitrogen than the batch (`1e-3 bar`). The counter-current limit is known: Brendelberger et al. (2015), nitrogen; Bulfin (2019), general.
- **Pump or nitrogen.** With the paper's costs and pump efficiency a pump beats nitrogen in every case tried, as the paper finds.
- **Limits.** Equilibrium, one temperature per step; no pressure drop, no heat exchange between hot and cold ceria. The factor of steam is 1.37 <!-- claim: r_a80_least --> to 4.91 <!-- claim: r_a80_most --> at `80 %` of the oxidation, 3.1 <!-- claim: r_s400_least --> to 7.1 <!-- claim: r_s400_most --> at a swing of `400 °C` and 1.2 <!-- claim: r_sbest_least --> to 6.6 <!-- claim: r_sbest_most --> at `679 °C`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cycle, demand functions for any oxygen carrier, the bed with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
