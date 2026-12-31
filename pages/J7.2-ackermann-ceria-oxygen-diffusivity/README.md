# J7.2: Ackermann et al. (2014): an oxygen diffusivity of ceria fitted to one cylinder, tested on a 1 mm pellet

A transient model of oxygen exchange in a ceria cylinder, with diffusion in the solid and a rate at its surface. The page scores three laws on four published weight curves and sets the printed diffusivity beside a pellet that others measured.

- **Structures:** `S6` (diffusion in two directions), `S4` (time march)
- **Reference:** S. Ackermann, J. R. Scheffe and A. Steinfeld, J. Phys. Chem. C 118(10), 5216-5225 (2014), doi `10.1021/jp500755t`, with its Supporting Information
- **Second sources:** N. Knoblauch et al., Phys. Chem. Chem. Phys. 17, 5849-5860 (2015), doi `10.1039/c4cp05742b` (the pellet); H.-I. Ji et al., Phys. Chem. Chem. Phys. 18, 21554-21561 (2016), doi `10.1039/c6cp01935h` (the oxygen balance of the gas and a surface rate)
- **Data:** Figs. 4, 7a, 8a, 11 and S5 of Ackermann et al. and Fig. 8 of Knoblauch et al., DIGITISED (tier 4); Tables 1 and 2 of Knoblauch et al.; stored constants of a joint fit (computed by `data/make_joint_fit.py`); the values of a second calculation. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Do not take the time of a small piece of ceria from the oxygen diffusivity that Ackermann et al. (2014) fitted to a cylinder about a centimetre in size. For the `1 mm` pellet that Knoblauch et al. (2015) reduced at `1410 °C`, inside the fitted range, it gives `90 %` of the change in 0.7 <!-- claim: pellet_printed_min --> minutes, or 2.5 <!-- claim: pellet_closed_min --> if the face on its support was closed, where their fitted time constant gives 11.6 <!-- claim: pellet_measured_min -->. The surface rate that Ji et al. (2016) measured on another dense sample gives 7.6 <!-- claim: pellet_ji_min --> minutes without any resistance in the solid, and the gas, which by our estimate needs 3 <!-- claim: gas_low_min --> to 5 <!-- claim: gas_high_min --> minutes to carry the oxygen away, may have added to it; the cause is not proven.** The weight curves of the cylinders do not show this, because a steeper diffusivity and a surface rate that rises with the oxygen pressure fit four of them about equally well. Ackermann et al. themselves write that "extrapolation to other conditions is questionable": weigh a piece of your own size, and raise the gas flow until the time no longer changes.

- **Open.** The surface, the gas, a face closed by the support, or several of these can make the pellet slower.
- **What the curves decide.** The joint scores (rms over the change) reach 0.029 <!-- claim: joint_steep_max -->, 0.034 <!-- claim: joint_surface_max --> and 0.033 <!-- claim: joint_both_max --> for the steeper diffusivity, the surface rate and both, and start at 0.072 <!-- claim: joint_printed_min --> for $Z/\delta$ with a new $Z$. The run at `0.35 atm`, where the authors report that their model fails, makes that difference.
- **A fifth curve**, left out of the fit, is matched less well by all the laws.
- **The plotted model points of Fig. S5 follow Eq. 12 as printed** (diffusivity outside the difference); Eq. 8 on the same nodes misses them by 6.5 % <!-- claim: eq8_nodes_figs5 --> of the change. Fig. 7a does not tell the two apart.
- **Two printed values.** $D_0$ has $10^{-4}$ in Table 2 and $10^4$ below Fig. 8; its line needs $10^4$.
- **Limits.** Digitised curves; CHOSEN gas before the first sample; oxidations against a reduction.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm model, Eq. 12 as printed, the series, the collocation, the gas balance), `test_model.py`, `data/` (digitised curves, tables, stored constants with the script that makes them, values of a second calculation).
