# J3.50: Stress-driven diffusion in electrode particles (O'Kane et al. 2022): when the modulus stops mattering

Lithium gradients stress the particles of a battery electrode, and stress wears the active material (the part that stores lithium) away. Stress also moves lithium. The page solves diffusion in a sphere with and without this coupling, compares both with the figures of O'Kane et al. (2022), and shows which constants then set the loss.

- **Structures:** `S4` (transient diffusion in one dimension), `S1` (slow loss over many cycles)
- **Reference:** S. E. J. O'Kane et al., Phys. Chem. Chem. Phys. 24, 7909-7922 (2022), doi `10.1039/d2cp00417h`, with its supplement. The coupled equation is eqs. 11 and 12 of W. Ai et al., J. Electrochem. Soc. 167, 013512 (2020). The open-circuit voltage and the origin of the diffusivity are from C.-H. Chen et al., J. Electrochem. Soc. 167, 080534 (2020). Zhang, Shyy and Sastry (2007), cited there for the coupled equation, was not read.
- **Data:** Figs. 5c, 5d, S2, S3 and two curves per panel of Fig. S4, DIGITISED (tier 6: results of the paper's program, not measurements); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In this battery model the stress in the positive electrode particles limits itself, because stress also drives diffusion: with that coupling the stiffness of the particles hardly matters, without it the electrode is gone in three cycles.**
O'Kane et al. (2022) compute how fast a lithium-ion cell loses active material when an uneven lithium content stresses its particles; the equations they print do not have the coupling, which is in the paper they take the stress model from (Ai et al. 2020), and their figures follow the equation with it.
With the printed constants (`1C` discharge, `0.3C` charge, `25 °C`) the positive electrode loses 12 <!-- claim: c5_first_cycle_pct --> % in the first cycle without the coupling and 0.26 <!-- claim: c5_loss_computed_pct --> % in `1000` cycles with it; their figure shows 0.27 <!-- claim: c5_loss_read_pct --> %.
The ratio θc of stress-driven to ordinary diffusion tells which constants count: at `110 to 350` in the positive electrode a tenfold modulus changes the loss by 1 <!-- claim: c6_E_x10_change_pct --> %, below 0.6 <!-- claim: theta_c_neg_charged --> in the negative electrode a doubled modulus nearly triples it.
Compute θc before you tune such a model, and count the coupling once: a diffusivity that was fitted with Fick's law, as the printed one was, may already contain the effect of stress.

- **What decides.** With the coupling and nothing fitted, the predicted loss constants of the positive electrode are 0.938 <!-- claim: c1_ratio_min --> to 1.006 <!-- claim: c1_ratio_max --> times the reading of Fig. 5d, those of the negative electrode 0.947 <!-- claim: c2_ratio_min --> to 0.984 <!-- claim: c2_ratio_max --> times that of Fig. 5c. Without the coupling the positive electrode is off by a factor 34404 <!-- claim: c1_uncoupled_min --> or more. The pattern over the six protocols does not decide: with the stress exponent and the critical stress refitted, the equation without the coupling follows it within a factor 1.028 <!-- claim: c10_m2_largest -->, but it then needs an exponent of 1.85 <!-- claim: c10_m2 --> where the paper prints `2`, and a critical stress 266 <!-- claim: c10_sigma_c_factor --> times the printed one.
- **Which constants count.** In the positive electrode θc is 111.9 <!-- claim: theta_c_pos_charged --> when charged and 346.3 <!-- claim: theta_c_pos_discharged --> when discharged. A tenth of the partial molar volume multiplies the loss by 42.6 <!-- claim: c8_Omega_x0p1 -->. In the negative electrode twice the modulus gives 2.86 <!-- claim: c7_Eneg_x2 --> times the loss.
- **Conditions.** The 1 <!-- claim: c6_E_x10_change_pct --> % holds for the ideal solution of the paper's model. With a thermodynamic factor from the open-circuit voltage a tenfold modulus gives 1.204 <!-- claim: c13_E_x10_mobility --> or 1.233 <!-- claim: c13_E_x10_chemical --> times the loss, for two readings of the printed diffusivity.
- **The diffusivity.** Chen et al. tuned it with a constant diffusivity on voltage curves, which does not separate the effect of stress from ordinary diffusion. Used that way, the coupling must be off, and the printed constants no longer give Fig. 5d.
- **Limits and notation of the paper.**
  - The time constant of the loss law is defined as "the time for one cycle" (p. 7913), without a value. The figures go with one hour for every protocol, the value in a public parameter file.
  - Table S4 prints an initial crack length of `2e-5 m`; Fig. S2 and the parameter file go with `2e-8 m`. This enters the third test only.
  - Eq. 23 prints the loss rate without a minus sign, and eq. 18 prints a factor 1/(3 r³) before the integral, a ninth of the mean; with it the prefactors of eqs. 17a and 17b agree with those of Ai et al.
- **What the page leaves open.** Most predictions are a few per cent low; the cause was not established. No measurement is used, and no absolute stress is claimed.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the particle, the closed forms, the readings, the refitted rivals, the studies as functions of a defect, and the reuse functions `theta_c` and `loss_per_throughput`), `test_model.py`, `data/` (four digitised figures and the check values, each with a provenance sidecar).
