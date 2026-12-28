# J3.50: Stress-driven diffusion in electrode particles (O'Kane et al. 2022): when the modulus stops mattering

Lithium gradients stress the particles of a battery electrode, and stress wears the active material (the part that stores lithium) away. Stress also moves lithium. The page solves diffusion in a sphere with and without this coupling, compares both with the figures of O'Kane et al. (2022), and shows which constants then set the loss.

- **Structures:** `S4` (transient diffusion in one dimension), `S1` (slow loss over many cycles)
- **Reference:** S. E. J. O'Kane et al., Phys. Chem. Chem. Phys. 24, 7909-7922 (2022), doi `10.1039/d2cp00417h`, with its supplement. The coupled equation is eqs. 11 and 12 of W. Ai et al., J. Electrochem. Soc. 167, 013512 (2020). The open-circuit voltage and the origin of the diffusivity are from C.-H. Chen et al., J. Electrochem. Soc. 167, 080534 (2020). Zhang, Shyy and Sastry (2007), cited there for the coupled equation, was not read.
- **Data:** Figs. 5c, 5d, S2, S3 and two curves per panel of Fig. S4, DIGITISED (tier 6: results of the paper's program, not measurements); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Stress in a battery particle also moves lithium, and that limits the stress itself: at the constants of the ageing model of O'Kane et al. (2022) the stiffness of the positive electrode particles then hardly changes the computed loss of active material.**
The equations they print leave this coupling out; Ai et al. (2020), whom they cite for the stress model, print it, and the figures of O'Kane et al. follow the equation with it if the time constant of their loss law, which they do not print, is one hour.
In their standard cycle at `25 °C` the positive electrode then loses 0.26 <!-- claim: c5_loss_computed_pct --> % in `1000` cycles; without the coupling it would lose 12 <!-- claim: c5_first_cycle_pct --> % in the first.
This rests on an ideal solution and on the printed partial molar volume, a swelling of 45 <!-- claim: r4_volume_printed_pct --> % per discharge: with the `4 to 6 %` that Chen et al. (2020) report and the thermodynamic factor of their measured voltage, a tenfold stiffness multiplies the loss 14 <!-- claim: c18_both_E_x10_min --> to 37 <!-- claim: c18_both_E_x10_max --> times.
So before you decide what to measure, compute the ratio θc of stress-driven to ordinary diffusion for your own constants, divided by the thermodynamic factor of your material; and if your diffusivity was fitted with Fick's law, as theirs was, leave the coupling out or fit again: without it the computed loss grows with the square of the stiffness.

- **The test.** With the coupling and that hour, the loss rates are 0.94 <!-- claim: c1_ratio_min --> to 1.01 <!-- claim: c1_ratio_max --> times those of Fig. 5d (positive) and 0.95 <!-- claim: c2_ratio_min --> to 0.98 <!-- claim: c2_ratio_max --> times those of Fig. 5c (negative). With the duration of a cycle, the paper's definition, they are 0.17 <!-- claim: c16_t0_cycle_min --> to 0.38 <!-- claim: c16_t0_cycle_max -->. Without the coupling the positive electrode is off by a factor above 34000 <!-- claim: c1_uncoupled_min -->.
- **Which constants count.** A tenfold modulus changes the loss of the positive electrode by 1 <!-- claim: c6_E_x10_change_pct --> % at the printed constants; a tenth of the partial molar volume multiplies it by 42.6 <!-- claim: c8_Omega_x0p1 -->.
- **The thermodynamic factor** corrects for a solution that is not ideal. It comes from the slope of the open-circuit voltage: 23 <!-- claim: c13_gamma_mean --> on average here. Whether the printed diffusivity contains it is open; the two readings give losses a factor 288 <!-- claim: c18_both_readings_min --> to 313 <!-- claim: c18_both_readings_max --> apart, so no absolute loss is claimed.
- **The diffusivity.** Chen et al. adjusted it by trial and error to discharge data. It may already contain the effect of stress; then the coupling must be off, and the printed constants no longer give Fig. 5d.
- **Left open.** Most predictions are a few per cent low; the cause was not established. The comparison is model against model.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the particle, the closed forms, the readings, the refitted rivals, the studies as functions of a defect, and the reuse functions `theta_c` and `loss_per_throughput`), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
