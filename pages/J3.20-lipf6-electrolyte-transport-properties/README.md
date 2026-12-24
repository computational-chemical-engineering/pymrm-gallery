# J3.20: LiPF6 electrolyte transport properties: how the pulse length sets the transference number

Landesfeind and Gasteiger (2019) get the transference number and the thermodynamic factor of LiPF6 electrolytes from the voltage left by a 15 min pulse in a symmetric lithium cell. The page solves the salt balance of that cell, applies the paper's recipe to the simulated voltage, and gives the size of the finite-length effect that the same group described in 2017.

- **Structures:** `S4` (diffusion in one domain, transient)
- **Reference:** J. Landesfeind and H. A. Gasteiger, J. Electrochem. Soc. 166(14), A3079-A3097 (2019), doi `10.1149/2.0571912jes` (journal page = PDF page + 3077). Also read: A. Ehrl et al., J. Electrochem. Soc. 164(4), A826-A836 and 164(12), A2716-A2731 (2017); A. Nyman et al., Electrochim. Acta 53, 6356-6365 (2008); L. O. Valøen and J. N. Reimers, J. Electrochem. Soc. 152(5), A882-A891 (2005). Hafezi and Newman (2000), Farkhondeh et al. and Krachkovskiy et al. are quoted through these papers, not consulted.
- **Data:** Fig. 6 of the 2019 paper (measured) and Fig. 7 of Ehrl et al., part II (simulated), DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Landesfeind and Gasteiger (2019) get the transference number $t_+$ and the thermodynamic factor of LiPF6 electrolytes from the voltage left by a 15 min pulse, with a formula that holds only while the concentration changes stay near the electrodes; the same group had shown by simulation that $t_+$ comes out too high when the pulse is too long, and had not used its own 16 min pulses for that reason (Ehrl et al., 2017). The 2019 paper judged 15 min short enough by comparing a diffusion length of 850 µm with `500 µm × 4.8`, but its diffusion equation, with $D/\tau$, gives `500 µm × √4.8` = 1100 µm. **In a model of the 2019 cell with the published diffusivities, an electrolyte with $t_+$ = 0.33 <!-- claim: c7_t_DMC --> (EC:DMC) or 0.28 <!-- claim: c7_t_EMC --> (EC:EMC) at 1 M and 50 °C is reported as `0.52` or `0.48` by the paper's recipe.** The same model reproduces the group's 2017 curve of $t_+$ against pulse time within 0.004 <!-- claim: c13_gap_window -->. At 20 °C the shift is `0.05` and 0.06 <!-- claim: c21_shift_20 -->; near 25 °C the corrected values lie further from other groups' measurements than the printed ones, so the measured voltages probably hold other errors too: the page gives the size of this one effect, not the true $t_+$.

- **Shorter pulses.** In the same model a pulse of `2 min` shifts the result by 0.0005 <!-- claim: c7_short_shift --> at most, `5 min` by 0.0275 <!-- claim: c7_middle_shift -->.
- **Trends.** At `1 M` the transference number still rises with temperature, but less. From `0` to `50 °C` the thermodynamic factor rises less than half as much as printed in 6 <!-- claim: c8_count --> of 6 cases.
- **Against other work.** Between `20` and `25 °C` the printed value is closer in 6 <!-- claim: c22_printed_closer --> of 6 comparisons.
- **Conflicts in print.**
  - 2019 paper: `300 µA` at all temperatures in the caption of Fig. 6 (p. A3087), `500 µA` at `50 °C` in Table I (used here).
  - Nyman et al.: Table 3 (p. 6364) prints a minus sign in the thermodynamic factor, Fig. 9 (p. 6362) plus (used here).
  - Valøen and Reimers: Eq. 14 prints ln; the coefficients of Table II fit log₁₀.
- **Limits.** The measured traces of Fig. 6 relax faster than the model in 7 <!-- claim: c20_steeper --> of 7 windows, also at `-10 °C`, where the cell length plays no part. Something left out acts on the voltage. The windows of Fig. 6 serve everywhere (CHOSEN).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell for many experiments at once, the recipes, the correction, the closed form `pulse_bias`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (three digitised files and the check values, each with a provenance sidecar).
