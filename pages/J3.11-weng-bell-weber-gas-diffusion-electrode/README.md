# J3.11: Weng, Bell and Weber (2018): what turns the CO current in planar and gas-diffusion electrodes for CO2 reduction

The one-dimensional model of Weng, Bell and Weber for the reduction of CO2 to CO on silver, rebuilt from the printed equations for a gas-diffusion electrode with a flooded and with a wetted catalyst layer, and for a planar electrode. The page compares it with the digitised curves of the paper and switches single terms off to see which one turns the CO current.

- **Structures:** `S3`, `S10`, `S7`
- **Reference:** L.-C. Weng, A. T. Bell and A. Z. Weber, Phys. Chem. Chem. Phys. 20, 16973-16984 (2018), doi `10.1039/c8cp01319e` (journal page = PDF page + 16972). The electronic supplement was not available.
- **Data:** Figs. 4 to 6 and 9 to 11, DIGITISED: the authors' simulated curves, not measurements, except five measured points in Fig. 4a that are shown without a verdict; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Weng, Bell and Weber simulate the reduction of CO2 to CO on silver and name one cause for two features of the CO current: CO2 is lost to the hydroxide that the electrode makes. For their planar electrode the rebuilt model agrees: without that reaction the current has no maximum. For their gas-diffusion electrodes the reaction is not what turns the curve of Fig. 9 near -1 V: without it the turn stays (6.7 <!-- claim: off_size_f --> and 24 <!-- claim: off_size_w --> points deep, against 3.1 <!-- claim: depth_base_f --> and 25 <!-- claim: depth_base_w --> with it), and it is gone when the pH in the overpotentials is held at its bulk value. The pH jumps there because the current, 210 <!-- claim: j_turn_f --> and 203 <!-- claim: j_turn_w --> mA/cm2 where the curve turns, has nearly used up the bicarbonate that the electrolyte supplies (236 <!-- claim: supply --> mA/cm2). That a higher pH slows the CO reaction is an assumption of the model, 2.75 <!-- claim: per_ph --> times per pH unit, and nothing here tests it for a real electrode.**

Pairs are flooded / wetted. Fig. 9 of the paper shows the change of the CO current when the catalyst loading is halved; the depth is the largest fall of that curve towards negative potential.

- **The paper is right that the rise of the pH makes the turn** (p. 16982), and its Eq. 29 contains the pH term. The page adds through which term the pH acts.
- **The verdict holds with the parameters as printed too:** the turn is 22.9 <!-- claim: printed_off_size_f --> / 27.0 <!-- claim: printed_off_size_w --> points deep without the reaction and absent with the pH held. Holding the pH is a thought experiment; at a flat surface it is an identity.
- **The reaction does cost CO current in places:** in the flooded layer beyond SHE -1.741 <!-- claim: cost_from --> V, and it makes the maximum of the planar electrode.
- **The buffer sets the place.** Without the step from bicarbonate to carbonate there is no turn.
- **Six departures from the printed parameters.** The drawn curves coincide with one electrolyte-side coefficient near `5.0e-5 m/s` for all species (Eq. 34 gives `1.5e-6` to `6.9e-6 m/s`), a homogeneous source per liquid volume, the intrinsic porosity in Eq. 16, an acid term of Eq. 28 `1e8` times larger, `298.15 K` instead of the printed `293.15 K`, and a solid conductivity without the porosity correction. No cause is claimed.
- **Misprints.** Eq. 19 (p. 16977) has a plus sign before the migration term. The caption of Fig. 5 (p. 16980) swaps panels b and c. Table 1 (p. 16977) labels the permeability of the catalyst layer as that of the diffusion medium.
- **Limits.** The article does not print Henry's constant, the electrolyte and layer of the planar case (CHOSEN and FITTED here) or the conversion between SHE and RHE. The case with a saturation curve (Figs. 7 and 8) is not built. The size of the pH term is a kinetic assumption that nothing here tests.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the electrodes on pymrm operators, the switches, the scores and the check-value table), `test_model.py`, `data/` (the digitised figures and the check values, each with a provenance sidecar).
