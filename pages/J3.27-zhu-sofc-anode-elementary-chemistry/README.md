# J3.27: Zhu et al. (2005): what the reforming kinetics are worth in a solid-oxide fuel cell anode

Zhu, Kee, Janardhanan, Deutschmann and Goodwin (2005) model an anode-supported solid-oxide fuel cell with 42 elementary surface steps on nickel, dusty-gas transport and a 5 cm fuel channel, and compare it with a case in which reforming and shift are at equilibrium everywhere in the anode. The page rebuilds both cases and follows the difference along the channel.

- **Structures:** `S2`, `S3`, `S9`, `S10`
- **Reference:** H. Zhu, R. J. Kee, V. M. Janardhanan, O. Deutschmann and D. G. Goodwin, J. Electrochem. Soc. 152(12), A2427-A2440 (2005), doi `10.1149/1.2116607`
- **Data:** Figs. 6 and 8, DIGITISED (tier 6: model curves of the paper, not measurements); independent check values. Borrowed: Fuller volumes (`A4.5`), NIST thermochemistry (`D3.8`). Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The paper finds the cell performance "quite similar" with elementary kinetics and at equilibrium (800 °C, 0.5 V, 5 cm), and the reason is that the fuel runs out: the printed efficiency of 39.2 % already uses 0.949 <!-- claim: u_low --> to 0.963 <!-- claim: u_high --> of the charge in the fuel. In a shorter cell the kinetics count. The current delivered up to about 2.4 cm is 1.102 <!-- claim: c9_peak --> times larger at equilibrium on the paper's two drawn curves, and 1.105 <!-- claim: c8_peak --> times (at 2.369 <!-- claim: c8_x --> cm) in the page's model; at the exit the model gives 1.027 <!-- claim: c8_exit -->. The number depends on the catalyst area: 1.066 <!-- claim: as_twice_peak --> with twice the printed area, 1.156 <!-- claim: as_half_peak --> with half of it.**

- **The current alone does not identify the kinetics.** Refitting the two exchange constants of the equilibrium case leaves 0.149 <!-- claim: c13_after --> A/cm². With the diffusivities free as well (factor 0.52 <!-- claim: c13_d -->) it follows the kinetic current to 0.018 <!-- claim: c13_three --> A/cm², within the reading error of 0.02, and the excess disappears (0.997 <!-- claim: c13_peak3 -->). The channel methane is then off by 0.057 <!-- claim: c13_ch4 -->.
- **Reforming stays far from equilibrium:** the largest Q/K in the channel is 0.0053 <!-- claim: c11_max --> from 0.5 cm to the exit.
- **The pressure rise is Knudsen friction:** 13.42 <!-- claim: c14_base --> kPa at the inlet, 0.21 <!-- claim: c14_h2 --> kPa when all species have the Knudsen coefficient of hydrogen.
- **Table I and thermodynamics.** Five of six internal loops close; the one through HCO gives -0.164 <!-- claim: c2_hco -->. The implied equilibrium constants are 0.524 <!-- claim: k_smr --> (reforming), 1.653 <!-- claim: k_wgs --> (shift) and 0.969 <!-- claim: k_h2o --> (hydrogen oxidation) times those of NIST at 800 °C. With these constants in the equilibrium case the largest ratio is 1.118 <!-- claim: r4_own_peak --> and the exit ratio 1.029 <!-- claim: r4_own_exit -->.
- **Misprints in the source, and how the page reads them:**
  - The anode is "1.22 cm thick" in the text (p. A2435) and 1220 µm in Table II; the table is used.
  - Table II gives the conductivity prefactor in S/cm; Eq. 27 needs S K/cm. The unit of the hydrogen desorption prefactor should be cm²/(mol s).
  - The reversible potential written with oxygen pressures has the opposite sign to Eq. 24; Eq. 24 is used.
  - The cathode exponents of Eq. 45 use F for a two-electron step; Eqs. 45-46 are used as printed.
  - The two panels of Fig. 4 are for different mixtures and cannot be subtracted.
  - The text puts the concentration overpotential between 0.1 and 0.2 V; the drawn difference in Fig. 6 falls to about 0.08 V near 1 cm.
- **A limit of the method:** at 0.8 V and 25 cm the kinetic efficiency is 57.95 <!-- claim: r7_kin --> %, equilibrium gives 57.27 <!-- claim: r7_nist --> % with NIST constants and 58.04 <!-- claim: r7_own --> % with those of Table I. The sign depends on the constants, so the page draws no conclusion there.
- **A missed window:** the self-convergence order on 20, 40 and 80 cells is 2.349 <!-- claim: c15_order -->, outside the planned 1.9 to 2.1. It falls towards 2 on finer grids; with a two-point wall gradient it is 1.982 <!-- claim: c15_two_point -->. The extrapolated current agrees with collocation.
- **Not tested:** the mechanism in this cell (there are no measurements of it), coke and nickel oxide.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (mechanism, dusty gas, cell law, the finite-volume anode, the collocation and initial-value routes, the channels and the studies), `test_model.py`, `data/`.
