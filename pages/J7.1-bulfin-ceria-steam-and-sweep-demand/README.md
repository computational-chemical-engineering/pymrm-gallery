# J7.1: Bulfin et al. (2015): how much steam and sweep gas a ceria cycle needs

A two-step ceria cycle makes hydrogen from steam with high-temperature heat: hot ceria (cerium oxide) gives off oxygen to nitrogen or a vacuum pump until a final oxygen pressure is reached, and cooler ceria takes oxygen from steam.
Bulfin et al. (2015) calculate its efficiency from equilibrium alone, for a batch of one composition at any time; the steam demand follows from the equilibrium ratio of hydrogen to steam, `exp(-G/RT)`, with the free energy G at the oxidation temperature.
**Their efficiency curves follow from their equations if RT in the whole exponent of the hydrogen equilibrium is taken at the reduction temperature; taken at the oxidation temperature, as the equation is printed, the same batch needs 2.8 <!-- claim: c6_least --> to 8.5 <!-- claim: c6_most --> times as much steam (`1500 °C`, temperature swing `500 °C`, `95 %` of the oxidation, final oxygen pressure `1e-5` to `0.1 bar`).**
The swing is the difference between the two temperatures; "`95 %` of the oxidation" means `95 %` of the oxygen that the ceria can take from pure steam.
With the equation as printed and the paper's costs and heat recovery, the best cycle stops the oxidation earlier, or has a larger swing, than the paper finds (reduction at `1400` to `1600 °C`); under the conditions above, steam that passes without mixing would save more than two thirds <!-- claim: saved_least --> of the steam.

- **Structures:** `S4` (a bed in time and place), `S5` (upwind convection, a spreading front), `S10` (the gas is an algebraic function of the ceria)
- **Reference:** B. Bulfin, F. Call, M. Lange, O. Lübben, C. Sattler, R. Pitz-Paal and I. V. Shvets, Energy & Fuels 29(2), 1001-1009 (2015), doi `10.1021/ef5019912`, with its Supporting Information (12 pages). Also read: S. Brendelberger, M. Roeb, M. Lange and C. Sattler, Solar Energy 122, 1011-1022 (2015), doi `10.1016/j.solener.2015.10.036`; B. Bulfin, Phys. Chem. Chem. Phys. 21, 2186-2195 (2019), doi `10.1039/C8CP07077F`; A. Lidor and B. Bulfin, Solar Compass 11, 100077 (2024), doi `10.1016/j.solcom.2024.100077`. Li et al. (2018), doi `10.1021/acs.energyfuels.8b02081`, is cited, not read.
- **Data:** calculated curves of the papers, no measurements: Supporting Information Figs. 1 to 5 from the vector paths, article Figs. 6 to 11 and Fig. 9 of the 2019 paper DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The conditions are those of the opening, unless stated otherwise.

**Exponent.** Of 16 ways to put the two temperatures into it, only the one in the opening follows all steam and CO2 curves; why is not established. The page lists further changes to printed constants and signs.

**Heat.** With nitrogen and a final oxygen pressure of `10^-2.3 bar`, the steam takes 63.6 <!-- claim: steam_heat_printed --> kJ per mole of ceria as printed and 10.4 <!-- claim: steam_heat_drawn --> kJ in the form that the curves follow. The best efficiency with nitrogen is 2.6 % <!-- claim: c7_sweep_printed_500 --> and 4.3 % <!-- claim: c7_sweep_drawn_500 -->.

**Swing.** With the printed equation the best swing is 679 <!-- claim: swing_sweep_printed --> °C with nitrogen and 634 <!-- claim: swing_pump_printed --> °C with a pump.

**Mixing.** Ten stirred cells in series need 2.66 <!-- claim: saving_steam_10 --> times less steam and 2.08 <!-- claim: saving_N2_10 --> times less nitrogen than the batch (printed equation, `1e-3 bar`). The limit without mixing was known: Brendelberger et al. (2015), Bulfin (2019).

**Limits.** Pressure drop and heat exchange between hot and cold ceria are left out. The factor of the opening is 1.37 <!-- claim: r_a80_least --> to 4.91 <!-- claim: r_a80_most --> at `80 %` of the oxidation and 1.2 <!-- claim: r_sbest_least --> to 6.6 <!-- claim: r_sbest_most --> at a swing of `679 °C`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cycle, demand functions for any oxygen carrier, the bed with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the digitised curves and the check values, each with a provenance sidecar).
