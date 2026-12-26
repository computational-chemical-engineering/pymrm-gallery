# F3.9: What a liquid mixing point is worth in a membrane tube: as much as a larger diffusivity (Hoff et al. 2004)

In a membrane contactor CO2 passes from a gas through the wall of thin tubes into an amine solution that flows laminarly, so the liquid at the wall fills up with CO2 while the core stays fresh. Hoff et al. (2004) advise points in the tubes where the liquid is mixed, and give no number for the gain. The page finds the number in the sensitivity tables of Hoff's thesis (2003), and tests the reading with a pymrm model of the tube.

- **Structures:** `S6` (laminar tube flow with radial diffusion)
- **Reference:** K. A. Hoff, O. Juliussen, O. Falk-Pedersen and H. F. Svendsen, Ind. Eng. Chem. Res. 43, 4908-4921 (2004), doi `10.1021/ie034325a` (journal page = PDF page + 4907). Second source, same module and runs, openly available: K. A. Hoff, Dr. Ing. thesis, NTNU 2003, https://hdl.handle.net/11250/248056 (printed page = PDF page - 14). The termolecular rate law is that of Aboudheir et al. (2003), doi `10.1016/j.ces.2003.08.014`, as on page `C2.24`.
- **Data:** uptakes, transfer coefficients and curves DIGITISED (tier 4) from the vector graphics of the thesis and from Fig. 3 of the paper; four printed sensitivity tables; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In a short tube three ideal mixing points raise the CO2 uptake by about as much as doubling the diffusivities of the amine and of the bound CO2 would, so a tube model without mixing points can already tell what they are worth.** For the tube of Hoff's thesis (2003) and a fresh solution his model then gives about half as much uptake again for `15 wt%` MEA (monoethanolamine) under `90 kPa` of CO2, but less than a tenth more for `30 wt%` MEA under `1 kPa`. His measured rates, all without mixing points, point to 33 % <!-- claim: mea_more_first --> to 65 % <!-- claim: mea_more_last --> for the `15 wt%` MEA at inlet loadings of `0.05` to `0.32`; the upper end is above what the model can give, a factor of about 1.56 <!-- claim: c3_gain --> with a saturated wall. For the `30 wt%` MEA, with `1 kPa` at the gas inlet and less further on, constants fitted to his rates give 7 % <!-- claim: fit_more_min --> to 12 % <!-- claim: fit_more_max -->.

**How to use it.** Run a tube model twice: as it is, and with both these diffusivities (not that of free CO2) multiplied by the square root of N+1. The ratio of the uptakes is about the gain of N mixing points, within 0.03 <!-- claim: gap_wall_max --> for up to three points and 0.06 <!-- claim: gap_wall9_fast --> for nine in the computed cases. The flow must be laminar, the points evenly spaced and mixing completely, less than about 1 % <!-- claim: free_share --> of the CO2 taken up still free at the outlet, and DL/(vR²) below about 0.03 <!-- claim: x_limit --> (D diffusivity of the amine, L length, R inner radius, v mean velocity). For longer tubes use `mixing_gain`. If the gas loses much CO2, put the same gas balance in both runs: the ratio is then about the gain of the whole apparatus.

**Why it works.** Near the wall a doubled diffusivity acts like a fourfold velocity, as do four sections that each start with mixed liquid.

**What to expect.** For `30 wt%` MEA in this tube at `40 °C`, `8.4 mm/s`, loading `0.2` and a fixed pressure, three points give factors of 1.106 <!-- claim: low_min_value --> to 1.210 <!-- claim: low_max_value --> at `1.1 kPa` and 1.310 <!-- claim: high_min_value --> to 1.440 <!-- claim: high_max_value --> at `5 kPa`, depending on the constants.

**How far to trust it.** The measured gains come from runs at other velocities. The rebuilt model comes within `15 %` of 10 <!-- claim: c5_within --> of `32` measured rates and misses the velocity exponent of 1 <!-- claim: c8_misses --> of `4` series, cause not established. Pressure drop, incomplete mixing and turbulent flow are outside the page.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the tube models, `mixing_gain` for another tube, and the studies as functions that take their defect as an argument), `test_model.py`, `data/` (digitised data, printed tables and check values, each with a provenance sidecar).
