# J3.37: Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants

- **Structures:** `S4` (transient transport), `S10` (algebraic charge balance), `S7` (separator and cathode, liquid and solids)
- **Reference:** K. Kumaresan, Y. Mikhaylik and R. E. White, J. Electrochem. Soc. 155(8), A576-A582 (2008), doi `10.1149/1.2937304`. Also read for the comparison of constants: M. Ghaznavi, PhD thesis, University of Waterloo (2015), and T. Zhang et al., Phys. Chem. Chem. Phys. 17, 22581-22586 (2015), manuscript. Not read: Ghaznavi and Chen, parts I to III.
- **Data:** points of the simulated curves of Figs. 3 to 7, DIGITISED (tier 4); check values from other scripts. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**To run the lithium-sulfur cell model of Kumaresan, Mikhaylik and White (2008), read the rate constants and solubility products of its four lithium salts (Table V) in mol/L, not in mol/m³.** At `0.394 A/m²` and `298 K` solid Li₂S then starts to form at 0.324 <!-- claim: c2_A --> and the voltage has its dip at 0.409 <!-- claim: c3_B --> Ah per g of sulfur, the two numbers that the paper prints; in the printed units the discharge stops at 0.22 <!-- claim: c4_end_as_printed_value --> Ah/g. Keep the printed molar volume of Li₂S, `2.768e-5 m³/mol`, which is that of the solid. The published curves after the dip correspond to about 2.75 <!-- claim: c6_volume_ratio --> times that volume, so a run with the printed value does not return them: its second voltage plateau falls by 3.4 <!-- claim: c8_fall_printed_mV --> mV between `1.0` and `1.5 Ah/g`, the published one by `32 mV`.

- **What the two numbers test.** The digits of Li₂S only. Of the other salts each of Li₂S₈, Li₂S₄ and Li₂S₂, alone in its printed unit, stops the discharge early. No digit of Li₂S₈ is tested.
- **The volume.** All sulfur of the cell as Li₂S fills 0.2897 <!-- claim: c6_bound --> of the cathode; Figs. 4 and 7 end at `0.7715` (DIGITISED). Volumes near `7.6e-5 m³/mol`, with the product of `k` and volume as printed, return all 6 <!-- claim: c7_six_reads --> reads scored. Why is not established.
- **The flux.** Eq. 13 read literally has the porosity to the power `2.5`; with the printed diffusion coefficients the S₄²⁻ profile of Fig. 3b corresponds to `1.5`.
- **Fig. 7b.** At the printed rate constant `0.05` the model ends at 1.386 <!-- claim: c14_end_printed_k --> Ah/g, the figure at `1.3355`; `15 %` more (fitted here) returns the curve. Table V and the caption of Fig. 7 print this constant with two different units.
- **Two routes.** A 0-D scipy script gives the unit, both points and the volume if it is told that the deposit forms in the cathode; the 1-D pymrm model calculates where it forms, and the end profiles.
- **Limits.** Temperature, conductivity, cut-off and grid were not found in the paper. Nothing is compared with a measured cell. The porosity next to the separator/cathode interface and the S₄²⁻ profile across it are not grid converged.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, closed forms, the 0-D route, the 1-D model and the studies that results and break table share), `test_model.py`, `data/`.
