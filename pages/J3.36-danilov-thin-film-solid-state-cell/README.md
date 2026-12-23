# J3.36: Danilov et al. (2011): a thin-film solid-state Li-ion cell and its recombination constant

A lithium film, `1.5 um` of Li3PO4 and `320 nm` of LiCoO2. The page solves the solid electrolyte (lithium ions that recombine with and dissociate from the matrix) and the electrode film, compares both with the paper's own drawn curves, and shows what the recombination constant sets: the largest steady current of the film.

- **Structures:** `S4` (transient transport in one dimension), `S10` (algebraic rows: electroneutrality and the current)
- **Reference:** D. Danilov, R. A. H. Niessen and P. H. L. Notten, J. Electrochem. Soc. 158(3), A215-A222 (2011), doi `10.1149/1.3521414`. Cited for single statements: S. D. Fabre et al., J. Electrochem. Soc. 159(2), A104-A115 (2012), doi `10.1149/2.041202jes`; N. Kazemi et al., Solid State Ionics 334, 111-116 (2019), doi `10.1016/j.ssi.2019.02.003` (accepted version read).
- **Data:** Figs. 3, 8, 11 and 12, DIGITISED from the vector paths (tier 4), Table II as printed, and independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the solid electrolyte of this model, mobile lithium ions form from bound lithium and recombine with the negative charge they leave behind. Danilov et al. print a recombination constant of `0.90e-8 m3/(mol s)`, but their own electrolyte curves follow from their table of constants only with a value of `0.90e-6`: at `51.2 C` the electrolyte then loses 101 <!-- claim: c10_loss_50s_figure --> mV after `50 s` and 110 <!-- claim: c10_loss_end_figure --> mV at the end of the drawn curve (`65.85 s`), where the paper gives `110 mV`, and the printed value gives 148 <!-- claim: c10_loss_50s_printed --> and 238 <!-- claim: c10_loss_end_printed --> mV. No other constant repairs this: with both diffusivities, the total lithium and the mobile fraction refitted together, the printed value needs a total lithium concentration (10.8 <!-- claim: c8_a0_free --> kmol/m3) below the mobile concentration that the paper draws (`17.2 kmol/m3`). In the model the recombination constant sets the largest steady current of the film, 59.5 <!-- claim: c11_rate_figure --> C against 22.5 <!-- claim: c11_rate_printed --> C, but that limit does not end this cell's discharge at `51.2 C`, because its electrode surface is full after 50.6 <!-- claim: c13_time_full --> s.**

These are comparisons with the paper's model curves (digitised), not with a measurement of the electrolyte. Which value is right for a real film stays open: neither is validated by a measurement here.

- **The same number is printed three times:** in Table II (p. A220), in the text (p. A221) and in Table II of Kazemi et al. (2019), with Danilov as corresponding author. The page cannot say why the drawn curves and the number differ.
- **Gap to the drawn curves without any fitted number.** Fig. 11 (15 times, diffusion and migration): 0.44 <!-- claim: c5_rms_no_offset_figure --> mV rms with the larger constant, 20.8 <!-- claim: c5_rms_no_offset_printed --> mV with the printed one. Fig. 8b (10 times): 0.47 <!-- claim: c9_fig8b_no_offset_figure --> and 23.1 <!-- claim: c9_fig8b_no_offset_printed --> mV.
- **With one time offset of `0.74 s` (CHOSEN).** Fig. 11: 0.11 <!-- claim: c5_rms_figure --> and 19.6 <!-- claim: c5_rms_printed --> mV rms. Fig. 12, largest gap: 0.054 <!-- claim: c6_max_figure --> and 2.68 <!-- claim: c6_max_printed --> kmol/m3. The cause of the offset is not established.
- **Not used in any fit.** The rest period of Fig. 11: 0.28 <!-- claim: c9_rest_figure --> and 16.8 <!-- claim: c9_rest_printed --> mV rms. The `3.2 C` loss of Fig. 8a: 0.02 <!-- claim: c9_low_current_figure --> and 6.98 <!-- claim: c9_low_current_printed --> mV off.
- **Refits.** At the printed constant the best refit of a single other constant leaves 5.5 <!-- claim: c8_single_best_rms --> mV rms on Fig. 11; four constants together leave 3.5 <!-- claim: c8_rms_bounded --> mV when the total lithium is held at or above the drawn mobile concentration. A free recombination constant comes out at 1.009 <!-- claim: c7_kr_alone --> times `0.90e-6` when it is fitted alone, and at 1.046 <!-- claim: c7_kr_all_free --> times when four others are free as well.
- **Largest steady current.** A limit of `51.2 C` belongs to a constant of 0.651 <!-- claim: c11_kr_at_51C -->`e-6 m3/(mol s)`. With the printed value the film would run out of mobile lithium after 69.7 <!-- claim: depletion_printed --> s at `51.2 C`.
- **Electrode.** The electrode panel of Fig. 12 follows from Table II as printed. With its constant diffusivity the surface is full at a charge about a fifth below the measured one at `3.0 V`. Fabre et al. question that diffusivity and Kazemi et al. let it vary with the lithium content.
- **Limits.** The interface kinetics, the equilibrium voltage and the cell voltage are not modelled. Fig. 10 (a projected surface) is not scored. The current per C-rate and the lithium content at the start are choices of the page. With the paper's own definitions the signs of Eqs. 16c and 16d are opposite to those of Eq. 18; the page uses Eq. 18.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the two-species model with pymrm, the paper's reduction, the limiting current, the electrode film, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (five digitised figures, Table II and the check values, each with a provenance sidecar).
