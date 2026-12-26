# J3.26: Udagawa et al. (2007): at constant current the voltage of an insulated steam electrolysis stack hides the ageing of its cells

Udagawa, Aguiar and Brandon (2007) print a one-dimensional model of a solid oxide cell that splits steam, for one cell in the middle of a large stack: two gas streams, the cell and the interconnect, under one voltage that is fixed by the mean current. The page rebuilds it from the printed equations, redraws the paper's figures, and compares an insulated stack with the same cell held at the inlet temperature when the cells age. It is a calculation; no stack was measured.

- **Structures:** `S3` (boundary-value problem along the cell), `S7` (four coupled temperatures), `S10` (the local current follows from one voltage)
- **Reference:** J. Udagawa, P. Aguiar and N. P. Brandon, J. Power Sources 166, 127-136 (2007), doi `10.1016/j.jpowsour.2006.12.081` (journal page = PDF page + 126). Also read, in part: M. Riegraf et al. (2025), `arXiv:2512.16488`, section "Compensating degradation"; V. Menon et al. (2014), Chem. Eng. Sci. 110, 83-93, Table 4; A. Buttler and H. Spliethoff (2018), Renew. Sustain. Energy Rev. 82, 2440-2454. Not read: Jensen et al. (2007), the source of the measured resistances; O'Brien et al. (2005), IMECE2005-81921.
- **Data:** Figs. 1 and 3 to 9, DIGITISED (tier 6): model curves of the paper. Table 4 of Menon et al. is the input of an estimate. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**An insulated stack of steam electrolysis cells that runs at constant current hardly shows in its voltage that the cells age; the outlet temperature shows it.** In the published cell (`5000 A/m²`, steam fed at `1023 K`, `80 %` of it converted), electrodes at half their activity raise the voltage of the insulated stack by about 15 <!-- claim: c6_stack_closed --> to 18 <!-- claim: c6_stack --> mV, against 110 <!-- claim: c6_held --> mV when the same cell is held at the inlet temperature. The outlet becomes 46 <!-- claim: c6_outlet --> to 47 <!-- claim: c6_outlet_closed --> K hotter instead, and a hotter cell conducts and reacts better. Run at constant voltage, with the steam flow following the current, the same stack does show the ageing: its current drops to 60 % <!-- claim: c17_stack --> of its first value, as in the cell at fixed temperature. This needs a stack that loses little heat and gets little sweep air.

The two ends of each range belong to two heat balances: the one printed in the paper, which redraws its figures, and one of this page that closes. The direction was known: Riegraf et al. (2025) say in words that ageing at a fixed current brings thermal gradients and that the current declines under voltage control. The page adds the size for one published cell, where it ends, the comparison at constant voltage in numbers, and a hand rule for the size.

- **Redraw.** With one number read from the flat line of Fig. 3 the printed equations give Fig. 5 within 0.25 <!-- claim: c4_T7000 --> K, the lines of Fig. 8 within 1.4 <!-- claim: c4_V7000 --> mV (RMS) and the printed voltages.
- **Other conditions.** Over 12 combinations of current (`2000` to `10,000 A/m²`) and inlet temperature (`973` to `1073 K`) the held cell's voltage rises 3.6 <!-- claim: c8_min --> to 6.8 <!-- claim: c8_max --> times as much as the stack's in the printed balance and 3.7 <!-- claim: c8_min_closed --> to 8.0 <!-- claim: c8_max_closed --> times in the closed one.
- **Cause.** The resistances fall with temperature. With their exponentials frozen the ratio is 1.23 <!-- claim: c7_frozen -->. A contact resistance that does not depend on temperature is masked too (5.56 <!-- claim: c8_contact -->), because the rest of the cell warms up.
- **Where it ends.** The ratio is 2 at a heat loss of 16.3 <!-- claim: c11_h --> W/(m² K) or at 4.34 <!-- claim: c11_air --> times the oxygen made in sweep air. Radiation to a furnace wall alone gives 24.3 <!-- claim: c11_h_low --> W/(m² K) with the printed emissivity, so a single cell that faces a furnace wall is hardly masked.
- **In practice.** A correction of the stack's voltage with the outlet temperature alone recovers 0.62 <!-- claim: c19_min --> to 1.86 <!-- claim: c19_max --> of the ageing over the 12 conditions; with the mean cell temperature 0.72 <!-- claim: c20_min --> to 1.05 <!-- claim: c20_max -->.
- **What the paper leaves open, and misprints.**
  - It prints no standard potential, reaction enthalpy, gas heat capacity or gas conductivity. Figs. 3 and 4 correspond to a reversible voltage 21.1 <!-- claim: offset_mV --> mV lower than NIST data give at `1023 K`; its Fig. 1 agrees with NIST. The page reads an entropy offset from Fig. 3; with NIST data the stack's rise is 19.0 <!-- claim: r_nist_stack --> mV.
  - Eq. 10 (p. 131) has the concentration ratios where a fuel cell anode has them. The drawn curves follow it as printed.
  - Table 3 (p. 132) prints the diffusivity in m⁻² s⁻¹; it must be m² s⁻¹.
- **Limits.** A calculation for steady states. A stack with heaters that hold its temperature, a stack at constant voltage and the time just after a change are outside the message. Ageing is one factor on the electrode activity.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the held cell, the hand rule and the reuse functions; then the page's studies as functions of one configuration, for the results and the break table), `test_model.py`, `data/` (the digitised figures, Table 4 of Menon et al. and the check values, each with a provenance sidecar).
