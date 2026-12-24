# B1.10: Feng and Stewart (1973): pore radii fitted to diffusion can leave the permeability open

Feng and Stewart (1973) describe diffusion and flow of gases in a porous solid by a network of pores, reduced to one or two lumped pore radii, and print the constants fitted to helium-nitrogen fluxes for 18 samples (for Harshaw including runs with a pressure gradient). The page computes what permeability each printed fit implies, what range of permeabilities the diffusion fluxes allow, and what that does to a plate with a pressure difference.

- **Structures:** `S9` (implicit multicomponent flux with a linear solve per face)
- **Reference:** C. Feng and W. E. Stewart, Ind. Eng. Chem. Fundam. 12(2), 143-147 (1973), doi `10.1021/i160046a001` (journal page = PDF page + 142). Gas properties from Bird, Stewart and Lightfoot (2002). The papers with the measured fluxes (Satterfield and Cadle 1968, Cunningham and Geankoplis 1968, Foster, Butt and Bliss 1967, Brown, Haynes and Manogue 1969) are cited by the paper, not consulted.
- **Data:** Tables I to III of the paper (tier 2, printed numbers) and independent check values. Each file has a provenance sidecar. The paper prints no flux and has no figure.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Diffusion measured at equal pressure can leave open how easily gas flows through the same porous solid: unless the runs reach low enough pressures, the diffusion flux tells how much wide pore there is but hardly how wide it is, and flow depends on that width squared. For 17 <!-- claim: n_common_wide --> of the 18 samples of Feng and Stewart (1973), pore distributions that keep the computed helium flux within `2 %` of the paper's two-radius fit differ in permeability by a factor of 23 <!-- claim: common_wide_min --> to 147 <!-- claim: common_low_max --> if pores up to `12 000 Å` are allowed, and still 8.9 <!-- claim: volume_min --> to 136 <!-- claim: volume_max --> if the pores wider than the radius printed at `97.7 %` of the pore volume, all taken as straight along the flux, hold no more than the other `2.3 %`. Only for the sample measured from `0.001 atm` is it 1.3 <!-- claim: common_cun -->, or 1.9 <!-- claim: span_min --> with pores up to twice its largest printed radius. So measure a flow: the paper, too, fits a permeability only where runs with a pressure gradient were available.**

**How low.** At the pressure p\* the lighter gas has equal Knudsen and molecular diffusivity in a pore: for helium and nitrogen near room temperature about `800` atm over the radius in angstrom. With pores up to `12 000 Å`, runs from a tenth of p\* of the widest (0.007 <!-- claim: p_tenth --> atm) to the paper's highest pressure leave a factor up to 5.1 <!-- claim: scan01_common_max -->; 0.007 <!-- claim: p_tenth --> to 0.07 <!-- claim: p_widest --> atm alone leaves up to 2033 <!-- claim: narrow_max -->. A few pores wider than the limit can carry much of the flow unseen.

**The printed fits.** Read as real pores, two radii imply 6.5 <!-- claim: ratio_high_min --> to 78 <!-- claim: ratio_max --> times the permeability of one radius in the 14 <!-- claim: n_high --> samples whose runs all lie above p\* of the wider fitted radius, and 1.1 <!-- claim: ratio_min --> to 5.3 <!-- claim: ratio_low_max --> times in the other 4 <!-- claim: n_low --> (partly algebra: the two-radius permeability and p\* both contain that radius). In 10 <!-- claim: n_ftest_high --> of the 14 the paper's F-test rejects the single radius. Agreement is no proof: in 3 <!-- claim: n_common_low_wide --> of the 4 the range with pores up to `12 000 Å` is 56 <!-- claim: common_low_wide_min --> to 147 <!-- claim: common_low_max -->. The 14 and 4 are no rule: with one pore limit for all samples the ranges do not split this way.

**Harshaw**, the only sample with printed permeabilities (`0.77` to `0.84`, 10⁻⁶ g cm s⁻² atm⁻¹, fitted to runs that include a pressure gradient): two radii imply 0.84 <!-- claim: beta_har_two --> against `0.82` printed, the single radius 0.05 <!-- claim: beta_har_one --> against `0.77`.

- **A plate.** At `5 %` pressure difference, the permeability of two radii instead of one changes the helium flux by a factor 1.0057 <!-- claim: plate_low_max --> or less in the 4 and 1.062 <!-- claim: plate_high_min --> to 2.76 <!-- claim: plate_max --> in the 14, each at its own mean pressure.
- **Assumed,** not printed in the paper: `298 K`, pure gases at the faces, the gas properties.
- **Credit.** The paper keeps the permeability as a separate constant, "better obtained by fitting (11) to mass flux measurements" (p. 144). The implied values and ranges are the page's.
- **Table I is used as printed;** the notebook lists inconsistent entries. For G-3B(2R) and G-35(3R) the two printed fits give fluxes 15 <!-- claim: gap_g3b --> and 19 <!-- claim: gap_g35 --> % apart at `1 atm`, more than Table III allows; cause not established.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the flux law, the ranges by linear programming, the plate solved by `pymrm.newton`, the second route, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Tables I to III and the check values, each with a provenance sidecar).
