# J7.2: Ackermann et al. (2014): an oxygen diffusivity of ceria fitted to one cylinder, tested on a 1 mm pellet

A transient model of oxygen exchange in a ceria cylinder, with diffusion in the solid and a rate at its surface. The page scores three laws on four published weight curves and sets the printed diffusivity beside a pellet that others measured.

- **Structures:** `S6` (diffusion in two directions), `S4` (time march)
- **Reference:** S. Ackermann, J. R. Scheffe and A. Steinfeld, J. Phys. Chem. C 118(10), 5216-5225 (2014), doi `10.1021/jp500755t`, with its Supporting Information
- **Second sources:** N. Knoblauch et al., Phys. Chem. Chem. Phys. 17, 5849-5860 (2015), doi `10.1039/c4cp05742b` (the pellet); H.-I. Ji et al., Phys. Chem. Chem. Phys. 18, 21554-21561 (2016), doi `10.1039/c6cp01935h` (the oxygen balance of the gas and a surface rate)
- **Data:** Figs. 4, 7a, 8a, 11 and S5 of Ackermann et al. and Fig. 8 of Knoblauch et al., DIGITISED (tier 4); Tables 1 and 2 of Knoblauch et al.; stored constants of a joint fit (computed by `data/make_joint_fit.py`); the values of a second calculation. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Do not take the time of a small piece of ceria from the oxygen diffusivity that Ackermann et al. (2014) fitted to a cylinder about a centimetre in size. A pellet `1 mm` thick, which Knoblauch et al. (2015) reduced at `1410 °C`, needed 11.6 <!-- claim: pellet_measured_min --> minutes for `90 %` of its change by their fitted time constant; the printed diffusivity gives 0.7 <!-- claim: pellet_printed_min --> minutes, or 2.5 <!-- claim: pellet_closed_min --> if the face on its support was closed, although temperature and oxygen pressure lie inside the range of the fit. Why the pellet is slower is not proven: the reaction at its surface, the gas that carries the oxygen off, a closed face or several of these can be the reason.** The weight curves of the cylinders cannot tell which law to carry to another size, because three different laws fit four of them about equally well. Ackermann et al. write themselves that "extrapolation to other conditions is questionable" and give small sizes as an example: weigh a piece of your own size, and raise the gas flow until the time no longer changes.

- **Surface.** The rate that Ji et al. (2016) measured on another dense sample gives the pellet 7.6 <!-- claim: pellet_ji_min --> minutes with no resistance in the solid, and 13.4 <!-- claim: pellet_ji_closed_min --> with its lower face closed. Their own sample, `0.56 mm` thick, needs about 240 <!-- claim: ji_sample_measured_s --> seconds for `90 %` by our reading of their Fig. 4; the printed diffusivity gives 11 <!-- claim: ji_sample_printed_s --> seconds.
- **Gas.** By our estimate the pellet needed 3 <!-- claim: gas_low_min --> to 5 <!-- claim: gas_high_min --> minutes to carry the oxygen away.
- **Which law.** On the four weight curves, the steeper diffusivity, the surface rate that rises with the oxygen pressure and both have a worst joint score of 0.029 <!-- claim: joint_steep_max -->, 0.034 <!-- claim: joint_surface_max --> and 0.033 <!-- claim: joint_both_max -->. The printed form with a new $Z$ has a best joint score of 0.072 <!-- claim: joint_printed_min -->, because of the run to `0.35 atm`, which the authors write their model does not describe. A fifth curve, not fitted, is matched less well by all.
- **Fig. S5.** Its model points follow Eq. 12 as printed; Eq. 8 on the same nodes misses them by 6.5 % <!-- claim: eq8_nodes_figs5 --> of the change.
- **Limits.** Digitised curves; a chosen gas before the first sample; laws fitted to oxidations, a pellet that was reduced.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm model, Eq. 12 as printed, the series, the collocation, the gas balance), `test_model.py`, `data/` (digitised curves, tables, stored constants with the script that makes them, values of a second calculation).
