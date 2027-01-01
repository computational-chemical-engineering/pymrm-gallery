# J3.37: Kumaresan, Mikhaylik and White (2008): a lithium-sulfur cell and the units of its precipitation constants

- **Structures:** `S4` (transient transport), `S10` (algebraic charge balance), `S7` (separator and cathode, liquid and solids)
- **Reference:** K. Kumaresan, Y. Mikhaylik and R. E. White, J. Electrochem. Soc. 155(8), A576-A582 (2008), doi `10.1149/1.2937304`. Also read for the comparison of constants: M. Ghaznavi, PhD thesis, University of Waterloo (2015), and T. Zhang et al., Phys. Chem. Chem. Phys. 17, 22581-22586 (2015), manuscript. Not read: Ghaznavi and Chen, parts I to III; Marinescu et al. (2016), doi `10.1039/C5CP05755H`.
- **Data:** points of the simulated curves of Figs. 3 to 7, DIGITISED (tier 4); check values from other scripts. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**To run the lithium-sulfur cell model of Kumaresan, Mikhaylik and White (2008), read the rate constants and solubility products of its four lithium salts (Table V) in mol/L, not in mol/m³, and keep the printed molar volumes.** At `0.394 A/m²` solid Li₂S then starts to form at 0.324 <!-- claim: c2_A --> Ah per g of sulfur, as the paper prints, and the discharge ends at 1.69 <!-- claim: c4_end_taken --> Ah/g, against `1.65` in the paper's figure; in the printed units it stops at 0.22 <!-- claim: c4_end_as_printed_value --> Ah/g. Only to redraw the paper's curves after the voltage dip (the small minimum between the two flat stretches), take a molar volume of Li₂S 2.75 <!-- claim: c6_volume_ratio --> times the printed one and divide the rate constant of Li₂S by the same factor. This factor is fitted here to the paper's figures, while the printed volume is that of the solid; with both changes the discharge ends where the paper's does and the supersaturation with Li₂S is largest at 0.409 <!-- claim: c3_B_larger --> Ah/g, as the paper prints. All comparisons are with the paper's simulations, not with a measured cell.

- **What to type in.** In SI units: the four rate constants times `1e-6`, the four solubility products times `1e9`; sulfur as printed. The table is at the top of the notebook.
- **What is tested.** The start of precipitation tests the solubility product of Li₂S; the largest supersaturation tests its rate constant times its molar volume (0.407 <!-- claim: c3_B --> Ah/g with the printed digits of both, in mol/L; 0.397 <!-- claim: c3_B_larger_printed_k --> with the larger volume alone). Li₂S₈, Li₂S₄ or Li₂S₂ alone in its printed unit stops the discharge early; the digits of Li₂S₈ are not tested.
- **The volume.** All sulfur as Li₂S fills 0.2897 <!-- claim: c6_bound --> of the cathode at the printed volume; Figs. 4 and 7 end at `0.7715` (DIGITISED). One number fitted here, `7.6e-5 m³/mol`, returns all 6 <!-- claim: c7_six_reads --> values read from its figures; four of them are one balance. Why is not established.
- **The flux.** Eq. 13 read literally has the porosity to the power `2.5`. With the larger volume, S₄²⁻ inside the cathode at the end (Fig. 3b) corresponds to `1.5`, the total in Ghaznavi's thesis (p. 16). With the printed volume the fall inside the cathode is nearer to `2.5`.
- **Faster Li₂S₂ (Fig. 7, curve b).** With the larger volume and the printed rate constant `0.05` the model ends at 1.386 <!-- claim: c14_end_printed_k --> Ah/g, the figure at `1.3355`; `15 %` more (fitted here) returns it. With the printed volume it ends at 1.65 <!-- claim: c14_end_printed_volume --> Ah/g.
- **Two routes.** A well-mixed (0-D) model that is told that the deposit forms in the cathode gives all but the profiles; the 1-D pymrm model calculates where it forms.
- **Limits.** Temperature, conductivity, cut-off and grid were not found in the paper and are chosen here. Porosity and S₄²⁻ next to the separator/cathode interface are not grid converged.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, closed forms, the 0-D route, the 1-D model and the studies that results and break table share), `test_model.py`, `data/`.
