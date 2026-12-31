# J7.2: Ackermann et al. (2014): an oxygen diffusivity of ceria fitted to one cylinder, tested on a 1 mm pellet

A transient model of oxygen exchange in a ceria cylinder, with diffusion in the solid and a rate at its surface. The page scores three laws on four published weight curves and sets the printed diffusivity beside a pellet that others measured.

- **Structures:** `S6` (diffusion in two directions), `S4` (time march)
- **Reference:** S. Ackermann, J. R. Scheffe and A. Steinfeld, J. Phys. Chem. C 118(10), 5216-5225 (2014), doi `10.1021/jp500755t`, with its Supporting Information
- **Second sources:** N. Knoblauch et al., Phys. Chem. Chem. Phys. 17, 5849-5860 (2015), doi `10.1039/c4cp05742b` (the pellet); H.-I. Ji et al., Phys. Chem. Chem. Phys. 18, 21554-21561 (2016), doi `10.1039/c6cp01935h` (the oxygen balance of the gas and a surface rate)
- **Data:** Figs. 4, 7a, 8a, 11 and S5 of Ackermann et al. and Fig. 8 of Knoblauch et al., DIGITISED (tier 4); Tables 1 and 2 of Knoblauch et al.; stored constants of a joint fit (computed by `data/make_joint_fit.py`); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Ackermann et al. (2014) fitted an oxygen diffusivity of ceria to the weight of a `1.1 cm` cylinder at `1400 to 1550 °C` and computed from it that a `10 µm` particle needs milliseconds and a `0.4 mm` strut seconds. Do not take a time for a small piece from this diffusivity: for the `1 mm` pellet that Knoblauch et al. (2015) reduced at `1410 °C` it gives `90 %` of the change in 0.7 <!-- claim: pellet_printed_min --> minutes, and they measured 11.6 <!-- claim: pellet_measured_min --> minutes, of which the gas alone may have needed 3 <!-- claim: gas_low_min --> to 6 <!-- claim: gas_linear_min --> minutes to carry the oxygen away (our estimate). The weight curves of that cylinder and of a smaller one do not fix the law: at `1450 °C` a steeper diffusivity, a surface rate that rises with the oxygen pressure, and both together fit them about equally well, and for the `10 µm` particle these give 0.6 <!-- claim: particle_steep_ms --> ms, 0.5 <!-- claim: particle_surface_s --> s and 0.4 <!-- claim: particle_both_s --> s. The authors write that "extrapolation to other conditions is questionable" and that surface effects take over in small pieces, and Knoblauch et al. write that their results "suggest" that even such a pellet is "surface reaction controlled". Measure a piece of your own size, at your own gas flow.**

- **Cause not established.** Surface, gas supply or both can make the pellet slower. The longest of the times that the three laws fitted to the cylinders give is 2.9 <!-- claim: pellet_laws_max_min --> minutes.
- **What the curves decide.** The joint scores (rms over the change) reach 0.029 <!-- claim: joint_steep_max -->, 0.034 <!-- claim: joint_surface_max --> and 0.033 <!-- claim: joint_both_max --> for the three laws and start at 0.072 <!-- claim: joint_printed_min --> for the printed form $Z/\delta$ with a new $Z$. The run at `0.35 atm`, where the authors report that their model fails, makes that difference. On a run left out of the fit the three laws score worse, 0.045 <!-- claim: b2_three_min --> to 0.064 <!-- claim: b2_three_max -->.
- **The plotted model points follow Eq. 12 as printed** (diffusivity outside the difference) within `1 %` of the change; Eq. 8 with the same $Z$ differs by 2.1 % <!-- claim: eq8_fig7a --> (Fig. 7a) and 5.2 % <!-- claim: eq8_figs5 --> (Fig. S5).
- **Two printed values.** $D_0$ has $10^{-4}$ in Table 2 and $10^4$ in the caption of Fig. 8; its line needs $10^4$. The smallest diffusivity is `1.5·10⁻⁵ cm²/s` in the abstract and `1.5·10⁻³` on p. 5221.
- **Limits.** Digitised curves; CHOSEN gas before the first sample and time shift; oxidations compared with a reduction.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm model, Eq. 12 as printed, the series, the collocation, the gas balance), `test_model.py`, `data/` (digitised curves, tables, stored constants with the script that makes them, check values).
