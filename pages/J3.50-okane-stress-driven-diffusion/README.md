# J3.50: Stress-driven diffusion in electrode particles (O'Kane et al. 2022): when the modulus stops mattering

Lithium gradients stress the particles of a battery electrode, and stress wears the active material (the part that stores lithium) away. Stress also moves lithium. The page solves diffusion in a sphere with and without this coupling, compares both with the figures of O'Kane et al. (2022), and shows which constants then set the loss.

- **Structures:** `S4` (transient diffusion in one dimension), `S1` (slow loss over many cycles)
- **Reference:** S. E. J. O'Kane et al., Phys. Chem. Chem. Phys. 24, 7909-7922 (2022), doi `10.1039/d2cp00417h`, with its supplement. The coupled equation is eq. 37 of X. Zhang, W. Shyy and A. M. Sastry, J. Electrochem. Soc. 154, A910 (2007), and eqs. 11 and 12 of W. Ai et al., J. Electrochem. Soc. 167, 013512 (2020). The open-circuit voltage and the origin of the diffusivity are from C.-H. Chen et al., J. Electrochem. Soc. 167, 080534 (2020).
- **Data:** Figs. 5c, 5d, S2, S3 and two curves per panel of Fig. S4, DIGITISED (tier 6: results of the paper's program, not measurements); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Stress in a battery particle also moves lithium, and that limits the stress itself: at the constants of the ageing model of O'Kane et al. (2022) the stiffness of the positive electrode particles then hardly changes the computed loss of active material.**
The equations they print leave this coupling out, two papers that they cite for the stresses (Zhang et al. 2007, Ai et al. 2020) print it, and the figures of O'Kane et al. follow the equation with it if two values that they do not print are one hour (the time constant of the loss law) and zero (the stress-free reference concentration).
In their standard cycle at `25 °C` the positive electrode then loses 0.26 <!-- claim: c5_loss_computed_pct --> % in `1000` cycles; without the coupling it would lose 12 <!-- claim: c5_first_cycle_pct --> % in the first.
That the stiffness hardly counts rests on an ideal solution and on the printed partial molar volume, a swelling of 45 <!-- claim: r4_volume_printed_pct --> % per discharge: with the `4 to 6 %` that Chen et al. (2020) report and the thermodynamic factor of their measured voltage, a tenfold stiffness multiplies the loss 14 <!-- claim: c18_both_E_x10_min --> to 37 <!-- claim: c18_both_E_x10_max --> times.
Your own cell may differ: if the diffusivity was fitted to data of the same particles, as Chen et al. fitted the printed one with Fick's law, the data fix the concentration differences and the computed loss grows with the square of the stiffness, with or without the coupling; the stiffness can stay unmeasured only if the diffusivity is known apart from the effect of stress and the ratio θc of stress-driven to ordinary diffusion is above about `10` times the thermodynamic factor.

- **The agreement.** With the coupling and these two values the loss rates are 0.94 <!-- claim: c1_ratio_min --> to 1.01 <!-- claim: c1_ratio_max --> times those of Fig. 5d (positive electrode) and 0.95 <!-- claim: c2_ratio_min --> to 0.98 <!-- claim: c2_ratio_max --> times those of Fig. 5c (negative). Without the coupling, also at one hour, the positive electrode is off by a factor above 34000 <!-- claim: c1_uncoupled_min -->.
- **The two values matter.** With the time for one cycle, the paper's definition of the time constant, the rates are 0.17 <!-- claim: c16_t0_cycle_min --> to 0.38 <!-- claim: c16_t0_cycle_max --> times those read. With half the charged concentration as reference, the standard cycle costs the positive electrode 2.2 <!-- claim: c16_reference_half --> times the loss read.
- **No absolute loss is claimed.** The thermodynamic factor can enter in two ways, with losses about `300` times apart. Model is compared with model; why most predictions are slightly low was not established.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the particle, the closed forms, the readings, the refitted rivals, the studies as functions of a defect, and the reuse functions `theta_c` and `loss_per_throughput`), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
