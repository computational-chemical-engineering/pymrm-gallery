# J3.26: Udagawa et al. (2007): at constant current the voltage of an insulated steam electrolysis stack hides most of the ageing of its cells

Udagawa, Aguiar and Brandon (2007) print a one-dimensional model of a solid oxide cell that splits steam, for one cell in the middle of a large stack: two gas streams, the cell and the interconnect, under one voltage that is fixed by the mean current. The page rebuilds it from the printed equations, redraws the paper's figures, and compares an insulated stack with the same cell held at the inlet temperature when the cells age. It is a calculation; no stack was measured.

- **Structures:** `S3` (boundary-value problem along the cell), `S7` (four coupled temperatures), `S10` (the local current follows from one voltage)
- **Reference:** J. Udagawa, P. Aguiar and N. P. Brandon, J. Power Sources 166, 127-136 (2007), doi `10.1016/j.jpowsour.2006.12.081` (journal page = PDF page + 126). Also read, in part: M. Riegraf et al. (2025), `arXiv:2512.16488`, section "Compensating degradation" and PDF p. 11; P. Aguiar, C. S. Adjiman and N. P. Brandon, J. Power Sources 138, 120-136 (2004), doi `10.1016/j.jpowsour.2004.06.040`, Eq. 37; V. Menon et al. (2014), Chem. Eng. Sci. 110, 83-93, Table 4; A. Buttler and H. Spliethoff (2018), Renew. Sustain. Energy Rev. 82, 2440-2454. Not read: Jensen et al. (2007), the source of the measured resistances. Abstract only: O'Brien et al. (2005), IMECE2005-81921.
- **Data:** Figs. 1 and 3 to 9, DIGITISED (tier 6): model curves of the paper. Table 4 of Menon et al. is the input of an estimate. Independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A solid oxide electrolysis stack is a pile of thin ceramic cells that split hot steam into hydrogen and oxygen with electric current. As the cells age, their resistance grows: the same current then needs more voltage and makes more heat.

**At constant current the voltage of an insulated steam electrolysis stack hides most of the ageing of its cells; the outlet temperature shows it.** In the cell of Udagawa et al. (`5000 A/m²`, steam fed at `1023 K`, `80 %` of it converted), electrodes at half their activity in all cells raise the voltage by 15 <!-- claim: c6_stack_closed --> to 18 <!-- claim: c6_stack --> mV per cell, against 110 <!-- claim: c6_held --> mV when the same cell is held at the inlet temperature. The outlet becomes 46 <!-- claim: c6_outlet --> to 47 <!-- claim: c6_outlet_closed --> K hotter instead, and a hotter cell conducts and reacts better. At constant voltage, with the steam flow following the current, the ageing does show: the current drops to about 60 % <!-- claim: c17_stack --> of its first value, about as in the held cell. This is a calculation, no stack was measured, and it needs a stack that loses little heat and gets little sweep air (air blown through to carry the oxygen away).

The 18 mV and 46 K belong to the paper's heat balance, with one constant velocity and mean gas properties per stream, which redraws its figures; the 15 mV and 47 K belong to the page's own, with the local gas flow and composition.

- **What was known.** Riegraf et al. (2025) say in words that at a fixed current ageing brings thermal gradients, and under voltage control a declining current. The page adds the size.
- **Other conditions.** From `2000` to `10,000 A/m²` and `973` to `1073 K`, at `40`, `80` and `90 %` steam use, the held cell's voltage rises 2.4 <!-- claim: c8_edge_min --> to 8.9 <!-- claim: c8_edge_max --> times as much as the stack's.
- **Cause.** The resistances fall with temperature. With their exponentials frozen the ratio is 1.23 <!-- claim: c7_frozen -->.
- **Where it ends.** At `5000 A/m²` and `1023 K` the ratio falls to 2 at a heat loss of 16.3 <!-- claim: c11_h --> W/(m² K) per cell area, or with 4.28 <!-- claim: c11_air --> times the oxygen made in sweep air. A single cell facing a furnace wall can lose more. At a higher current the same loss matters less.
- **In practice.** A voltage corrected with the outlet temperature recovers 0.28 <!-- claim: c19_min --> to 1.86 <!-- claim: c19_max --> of the ageing (electrodes at half activity, `80 %` steam use); with the mean cell temperature, which needs sensors inside, 0.70 <!-- claim: c20_min --> to 1.06 <!-- claim: c20_max -->.
- **Limits.** The entropy of the reaction is read from Fig. 3; with NIST data the stack's rise is 19.0 <!-- claim: r_nist_stack --> mV per cell. Steady states only, and all cells age alike: fresh neighbours would cool one aged cell, whose voltage then shows more. Heaters that hold the temperature end the effect.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell, the held cell, the hand rule and the reuse functions; then the page's studies as functions of one configuration, for the results and the break table), `test_model.py`, `data/` (the digitised figures, Table 4 of Menon et al. and the check values, each with a provenance sidecar).
