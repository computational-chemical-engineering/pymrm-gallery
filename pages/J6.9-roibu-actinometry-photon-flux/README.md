# J6.9: Roibu et al. (2018): photon flux by actinometry in a flow microreactor, and what a flat flux does not fix

Roibu et al. (2018) measure the photon flux in a round flow microreactor with a visible-light actinometer. They choose the one optical path that makes the flux equal at six concentrations. The page recovers their path and flux from their printed table, reads the same table with the chords of a circle, gives a design rule for the experiment, and resolves the channel cross-section with pymrm.

- **Structures:** `S2` (plug-flow march), `S6` (resolved cross-section marched along the channel)
- **Reference:** A. Roibu, S. Fransen, M. E. Leblebici, G. Meir, T. Van Gerven and S. Kuhn, Sci. Rep. 8, 5421 (2018), doi `10.1038/s41598-018-23735-2`, with its supplement. The light models with chords, the intervals, the design rule and the resolved channel are the page's own.
- **Data:** Tables 2 and 3 (printed, tier 2) carry the headline; Figs. 2b, 2d, 4c, 4d, 5 and SI Figs. S2, S3, S7c, S8 are DIGITISED and serve as checks; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A flux that does not change with concentration is not proof of the flux. One path for all rays, the paper's model, gives 0.08822 <!-- claim: c2_path --> cm and 7.835 <!-- claim: c2_flux --> in units of `1e-8 Einstein/s`. With the chords of the circle the same table fits as well, at a mean path of 0.08470 <!-- claim: c3_path --> cm and a flux that is 4.98 <!-- claim: c3_gain_pct --> % higher. With chords and no fitted path the flux is 9.22 <!-- claim: normal_gain_pct --> % higher than with the paper's model, and the replicates do not reject that fit (p = 0.118 <!-- claim: normal_p -->), although a fitted path is preferred (p = 0.0085 <!-- claim: c6_p_value -->). The table does not rank the two fitted models; the geometry of a round channel favours the chords. The flux of one run differs between them by `2 %` at an absorbance of 2.792 <!-- claim: c8_A_value --> over the channel diameter for residence times of `3 to 33 s`, and by less at higher absorbance; for `33 to 330 s` that takes 3.143 <!-- claim: c8_A_long -->.**

- **The gap is between two named light models, both fitted.** It is no error of the paper and no upper limit: a gamma law of the paths gives 9.203 <!-- claim: gamma_mu_flux --> and an exponential one 11.397 <!-- claim: exponential_flux --> (`1e-8 Einstein/s`) at an equal fit. Fluxes read from single residence times differ by 5.40 <!-- claim: rise_s7c_pct --> % in one run and by -8.20 <!-- claim: fall_s8_pct --> % in another.
- **The path has a wide interval.** At `95 %`: 0.0840 <!-- claim: c5_lo --> to 0.0925 <!-- claim: c5_hi --> cm with one path. With chords the path is still 7.85 <!-- claim: excess_chords_pct --> % longer than the average chord. A tilted beam, light returned at the glass, or a flow cell that reads 2.51 <!-- claim: cell_chords_pct --> % low could each explain it; the table cannot tell them apart.
- **Slow mixing in a straight laminar channel** (diffusivity `1e-5 cm2/s`, assumed in the supplement) changes the flux of a single run by -1.050 <!-- claim: app_first --> to -0.467 <!-- claim: app_last --> %. In the fit it goes into the path (-1.329 <!-- claim: c10_laminar_value --> %) and hardly into the flux (-0.031 <!-- claim: c9_base_pct --> %). In the `8.1 mA` run it is -2.917 <!-- claim: c15_low_value --> % while S against time stays straight, so a straight line does not show that the channel is mixed. It does not show the opposite either.
- **Misprints.**
  - p. 8: the flux at `8.1 mA` is printed as `2.37e-8`; it must be `2.37e-7`, which gives a conversion of 32.2 <!-- claim: c13_hi --> % at `33 s` (print `31.8 %`).
  - Table 3 (p. 9) repeats the absorbance column of Table 2, which belongs to the shorter path. The caption of Fig. 4d (p. 7) gives another concentration than its legend and the text; so does the caption of SI Fig. S7 (SI p. 8). The text (p. 5) points to Fig. 2c for a curve in Fig. 2b.
- **Limits.** The average absorption coefficient is CHOSEN inside the window of the printed products. Bends, reflection losses and a non-uniform irradiance are not modelled. The high concentration of the design rule reads 2.513 <!-- claim: c8_cell --> in the paper's own flow cell, so it needs dilution or a shorter cell.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the light models and fits, the resolved channel on pymrm operators, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the printed tables, the digitised figures and the check values, each with a provenance sidecar).
