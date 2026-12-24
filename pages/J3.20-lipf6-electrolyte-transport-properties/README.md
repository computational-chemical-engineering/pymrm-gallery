# J3.20: LiPF6 electrolyte transport properties: how the pulse length shifts the reported transference number

Landesfeind and Gasteiger (2019) get the transference number and the thermodynamic factor of LiPF6 electrolytes from the voltage left by a 15 min pulse in a symmetric lithium cell. The page solves the salt balance of that cell, applies the paper's recipe to the simulated voltage, gives the size of the finite-length effect that the same group described in 2017, and compares it with a second effect that the measured voltages of the paper allow.

- **Structures:** `S4` (diffusion in one domain, transient)
- **Reference:** J. Landesfeind and H. A. Gasteiger, J. Electrochem. Soc. 166(14), A3079-A3097 (2019), doi `10.1149/2.0571912jes` (journal page = PDF page + 3077). Also read: A. Ehrl et al., J. Electrochem. Soc. 164(4), A826-A836 and 164(12), A2716-A2731 (2017); A. Nyman et al., Electrochim. Acta 53, 6356-6365 (2008); L. O. Valøen and J. N. Reimers, J. Electrochem. Soc. 152(5), A882-A891 (2005); two preprints of Lehnert et al., arXiv `2401.09173` (2024) and `2512.13225` (2025). Hafezi and Newman (2000), Farkhondeh et al. and Krachkovskiy et al. are quoted through these papers, not consulted.
- **Data:** Fig. 6 and points of Figs. 8d and 8e of the 2019 paper (measured) and Fig. 7 of Ehrl et al., part II (simulated), DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The transference number $t_+$ is the share of the current that the lithium ions carry in an electrolyte of uniform concentration; battery models need it, and Landesfeind and Gasteiger (2019) tabulate it for LiPF6 electrolytes from the voltage that a `15 min` current pulse leaves in a cell with two lithium electrodes. Their formula holds only while the concentration changes at the two electrodes do not meet; the same group had shown by simulation in 2017 that a longer pulse makes $t_+$ come out too high, and the 2019 paper checked its pulse by a length comparison and by the shape of the voltage curve. **In a model of the 2019 cell at `50 °C` and `1 M`, with the published diffusivity, an electrolyte with $t_+$ = 0.33 <!-- claim: c7_t_DMC --> passes both checks and is still reported as 0.52 <!-- claim: c7_reported_DMC --> (solvent EC:DMC); at `20 °C` the shift is 0.05 <!-- claim: c21_shift_20_DMC -->.** The measured voltages that the paper prints (`2 M`, EC:EMC) fall faster than this model, and a second effect that would explain it works the other way and can be about as large. So the printed values are not shown to be too high: take $t_+$ at `50 °C` as uncertain by about 0.2 <!-- claim: c7_fall_DMC -->, and run a cell model with both values.

- **In practice.** From `30 °C` up run a model as printed and with the pulse length taken out ($1-t_+$ divided, TDF multiplied by $q$ of `pulse_bias`); neither is known to be better.
- **EC:EMC.** 0.28 <!-- claim: c7_t_EMC --> is reported as `0.48` at `50 °C`; at `20 °C` the shift is 0.06 <!-- claim: c21_shift_20_EMC -->.
- **Check.** The model redraws the simulated 2017 curve within 0.004 <!-- claim: c13_gap_window -->.
- **Trends.** With the pulse length taken out $t_+$ at `1 M` rises less from `0` to `50 °C`.
- **Other sources.** Between `20` and `25 °C` the printed value is closer for 5 <!-- claim: c22_printed_closer --> of 5 values, which also fits the second effect; a 2025 preprint suspects porous lithium and surface layers behind the difference.
- **Limits.** The traces of Fig. 6 fall faster than the model in 7 <!-- claim: c20_steeper --> of 7 windows; the measured diffusivity closes about half the gap from `20 °C` up. Its windows serve everywhere (CHOSEN).
- **Conflicts in print.** `50 °C`: `500 µA` in Table I (used), `300 µA` at Fig. 6. Nyman: minus in Table 3, plus in Fig. 9 (used). Valøen: ln in Eq. 14, log₁₀ fits Table II.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the cell for many experiments at once, the recipes, the function `correct`, the closed form `pulse_bias`, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (four digitised files and the check values, each with a provenance sidecar).
