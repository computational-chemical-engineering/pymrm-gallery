# J3.37: Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants

- **Structures:** `S4` (transient transport), `S10` (algebraic charge balance), `S7` (separator and cathode, liquid and solids)
- **Reference:** K. Kumaresan, Y. Mikhaylik and R. E. White, J. Electrochem. Soc. 155(8), A576-A582 (2008), doi `10.1149/1.2937304`. Also read for the comparison of constants: M. Ghaznavi, PhD thesis, University of Waterloo (2015), and T. Zhang et al., Phys. Chem. Chem. Phys. 17, 22581-22586 (2015), manuscript. Not read: Ghaznavi and Chen, parts I to III.
- **Data:** points of the simulated curves of Figs. 3 to 7, DIGITISED (tier 4); check values from other scripts. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**To run the lithium-sulfur cell model of Kumaresan, Mikhaylik and White (2008), read the rate constants and solubility products of its four lithium salts (Table V) in mol/L, not in mol/m³.** At `0.394 A/m²` and `298 K` solid Li₂S then starts to form at 0.324 <!-- claim: c2_A --> Ah per g of sulfur, as the paper prints; in the printed units the discharge stops at 0.22 <!-- claim: c4_end_as_printed_value --> Ah/g. From the voltage dip on (the small minimum between its two flat stretches) the published curves correspond to a molar volume of Li₂S about 2.75 <!-- claim: c6_volume_ratio --> times the printed one, and with that volume (and the product of rate constant and volume as printed) the model also returns the second number that the paper prints, the strongest supersaturation with Li₂S at 0.409 <!-- claim: c3_B_larger --> Ah/g (0.407 <!-- claim: c3_B --> with the printed volume). To model a cell, keep the printed volume, which is that of the solid. All comparisons are with the paper's simulations, not with a measured cell.

- **What the two numbers test.** Two constants of Li₂S only. Each of Li₂S₈, Li₂S₄ and Li₂S₂, alone in its printed unit, stops the discharge early. No digit of Li₂S₈ is tested.
- **The volume.** All sulfur of the cell as Li₂S fills 0.2897 <!-- claim: c6_bound --> of the cathode at the printed volume (Ghaznavi's Fig. 3.23 ends there too); Figs. 4 and 7 end at `0.7715` (DIGITISED). A volume near `7.6e-5 m³/mol` returns all 6 <!-- claim: c7_six_reads --> reads scored. Why is not established.
- **The flux.** Eq. 13 read literally has the porosity to the power `2.5`. With the larger volume, the S₄²⁻ profile of Fig. 3b inside the cathode corresponds to `1.5`, the total exponent of Ghaznavi's thesis (p. 16).
- **Fig. 7b.** With the larger volume and the printed rate constant `0.05` of Li₂S₂ the model ends at 1.386 <!-- claim: c14_end_printed_k --> Ah/g, the figure at `1.3355`; `15 %` more (fitted here) returns its end and the four reads. With the printed volume it ends at 1.65 <!-- claim: c14_end_printed_volume --> Ah/g.
- **Two routes.** A 0-D scipy script gives the unit, both points and the volume if it is told that the deposit forms in the cathode; the 1-D pymrm model calculates where it forms, and the end profiles.
- **Limits.** Temperature, conductivity, cut-off and grid were not found in the paper. The porosity next to the separator/cathode interface and the fall of S₄²⁻ across it are not grid converged.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, closed forms, the 0-D route, the 1-D model and the studies that results and break table share), `test_model.py`, `data/`.
