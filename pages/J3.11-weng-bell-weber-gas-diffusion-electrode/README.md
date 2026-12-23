# J3.11: Weng, Bell and Weber (2018): loss of CO2 to hydroxide, or local pH, in planar and gas-diffusion electrodes for CO2 reduction

The one-dimensional model of Weng, Bell and Weber for the reduction of CO2 to CO on silver, rebuilt from the printed equations for a gas-diffusion electrode with a flooded and with a wetted catalyst layer, and for a planar electrode. The page compares it with the digitised curves of the paper and switches single terms off to see which one makes the maximum of the planar CO current and which one reverses the half-loading curve (Fig. 9).

- **Structures:** `S3`, `S10`, `S7`
- **Reference:** L.-C. Weng, A. T. Bell and A. Z. Weber, Phys. Chem. Chem. Phys. 20, 16973-16984 (2018), doi `10.1039/c8cp01319e` (journal page = PDF page + 16972). The electronic supplement was not available.
- **Data:** Figs. 4 to 6 and 9 to 11, DIGITISED: the authors' simulated curves, not measurements, except five measured points in Fig. 4a that are shown without a verdict; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Weng, Bell and Weber simulate electrodes that reduce CO2 to CO on silver and trace two features of the CO current to one loss: CO2 reacts with the hydroxide that the electrode makes. In the rebuilt model this holds for the maximum of the CO current at a planar electrode, which is gone without that reaction. It does not hold for a feature of their gas-diffusion electrodes: halving the catalyst loading costs a smaller and smaller share of the CO current as the potential becomes more negative, until near -1 V that share grows again. In a catalyst layer with gas in its pores it grows by 25 <!-- claim: depth_base_w --> percentage points, by 24 <!-- claim: off_size_w --> without that reaction, and not at all when the electrode reactions do not feel the rise of the pH. That a higher pH slows the CO reaction, 2.75 <!-- claim: per_ph --> times per pH unit at a fixed potential, is an assumption of the model, and nothing here tests it for a real electrode.**

The -1 V is against the reversible hydrogen electrode (RHE), as on the paper's axis. In a catalyst layer whose pores are full of liquid the same three numbers are 3.1 <!-- claim: depth_base_f -->, 6.7 <!-- claim: off_size_f --> and 0 <!-- claim: depth_held_f --> percentage points. The paper is right that the rise of the pH makes the turn (p. 16982); the page adds through which term it does so. The turn comes where the total current, 210 <!-- claim: j_turn_f --> mA/cm2 (pores full of liquid) or 203 <!-- claim: j_turn_w --> mA/cm2 (gas in the pores), approaches the 236 <!-- claim: supply --> mA/cm2 whose hydroxide the bicarbonate from the electrolyte can bind; about 5 <!-- claim: hco3_av_f --> % of the bulk bicarbonate is then left in the layer, on average.

Pairs are flooded (pores full of liquid) / wetted (gas in the pores). Fig. 9 of the paper shows the change of the CO current when the catalyst loading is halved; the depth of the turn is the largest fall of that curve towards negative potential, read at the potentials of the figure.

- **With the parameters as printed the two switches act in the same way, on a turn at another place:** it starts at SHE -1.20 <!-- claim: printed_start_f --> V, and is 4.2 <!-- claim: printed_base_f --> / 10.3 <!-- claim: printed_base_w --> percentage points with all terms, 22.9 <!-- claim: printed_off_size_f --> / 27.0 <!-- claim: printed_off_size_w --> without the reaction and absent with the pH held. Holding the pH is a thought experiment; at a flat surface it is an identity.
- **The reaction does cost CO current in places:** in the flooded layer beyond SHE -1.741 <!-- claim: cost_from --> V, and it makes the maximum of the planar electrode.
- **The buffer sets the place.** Without the step from bicarbonate to carbonate there is no turn.
- **Six departures from the printed parameters.** The drawn curves coincide with one electrolyte-side coefficient near `5.0e-5 m/s` for all species (Eq. 34 gives `1.5e-6` to `6.9e-6 m/s`), a homogeneous source per liquid volume, the intrinsic porosity in Eq. 16, an acid term of Eq. 28 `1e8` times larger, `298.15 K` instead of the printed `293.15 K`, and a solid conductivity without the porosity correction. The coefficient and the factor `1e8` are fitted to the figures; the other four are choices between readings. No cause is claimed.
- **Misprints.** Eq. 19 (p. 16977) has a plus sign before the migration term. The caption of Fig. 5 (p. 16980) swaps panels b and c. Table 1 (p. 16977) labels the permeability of the catalyst layer as that of the diffusion medium.
- **Limits.** The article does not print Henry's constant, the boundary layer of the planar case or the conversion between SHE and RHE, and does not say whether the planar case uses the electrolyte of the text (electrolyte CHOSEN and layer FITTED here). The case with a saturation curve (Figs. 7 and 8) is not built, and the reversal of Fig. 8 near -1 V is not tested. The size of the pH term is a kinetic assumption that nothing here tests.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the electrodes on pymrm operators, the switches, the scores and the check-value table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
