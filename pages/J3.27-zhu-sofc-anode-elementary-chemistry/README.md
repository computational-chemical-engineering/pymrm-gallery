# J3.27: Zhu et al. (2005): what the reforming kinetics are worth in a solid-oxide fuel cell anode

Zhu, Kee, Janardhanan, Deutschmann and Goodwin (2005) model an anode-supported solid-oxide fuel cell with 42 elementary surface steps on nickel, dusty-gas transport and a 5 cm fuel channel, and compare it with a case in which reforming and shift are at equilibrium everywhere in the anode. The page rebuilds both cases and follows the difference along the channel.

- **Structures:** `S2`, `S3`, `S9`, `S10`
- **Reference:** H. Zhu, R. J. Kee, V. M. Janardhanan, O. Deutschmann and D. G. Goodwin, J. Electrochem. Soc. 152(12), A2427-A2440 (2005), doi `10.1149/1.2116607`
- **Data:** Figs. 6 and 8, DIGITISED (tier 6: model curves of the paper, not measurements); points of Fig. 4, DIGITISED (tier 4: measurements of Jiang and Virkar 2003 as the paper reproduces them, and one computed curve); independent check values. Borrowed: Fuller volumes (`A4.5`), NIST thermochemistry (`D3.8`). Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the solid-oxide fuel cell of Zhu et al. (2005), which turns methane into hydrogen inside its nickel anode, the total current says little about how fast that reaction is, because the fuel is almost used up (feed 66 % H₂, 22 % CO, 12 % CH₄; 800 °C, 0.5 V, 5 cm channel).** Their printed efficiency of 39.2 % means that 95 % <!-- claim: u_low --> to 96 % <!-- claim: u_high --> of the charge the fuel can give has become current, so at the same feed and voltage a faster reaction can add at most 5.4 % <!-- claim: c10_high -->. The authors themselves find the cell performance integrated over the entire channel "quite similar" for 42 elementary reaction steps on the nickel and for a gas that is at chemical equilibrium everywhere in the anode, with more current upstream and less downstream at equilibrium. This page adds the size of the difference: summed from the inlet it is largest at 2.4 <!-- claim: c8_x --> cm, where equilibrium has delivered 1.10 <!-- claim: c9_peak --> times the current of the 42 steps, on the curves of the paper's Fig. 8 and in this page's model (1.07 <!-- claim: as_twice_peak --> with twice the printed nickel area, 1.16 <!-- claim: as_half_peak --> with half of it).

- **A refit can hide the difference. The computed curves of Fig. 4 exclude it; the measured ones do not exclude the lower diffusivities, but their halfway points do not agree with them either.** With the two exchange constants and the diffusivities free (factor 0.52 <!-- claim: c13_d -->) the equilibrium case follows the kinetic current to 0.017 <!-- claim: c13_three --> A/cm² and the excess is gone (largest ratio 0.998 <!-- claim: c13_peak3 -->), but the computed curves of the paper's Fig. 4 would then end at 1.58 <!-- claim: c13_f25 --> and 3.06 <!-- claim: c13_f50 --> A/cm², at 0.62 <!-- claim: c13_fig4 --> of the drawn end points or less. At the ends of the curves measured by Jiang and Virkar (2003) in the same figure, for 85 % H₂ and less, the model with the lower diffusivities comes close (largest distance 0.15 <!-- claim: c13_end --> A/cm²) and the model with the Fuller values is too high (smallest excess 0.45 <!-- claim: r2_end_low -->); halfway the lower diffusivities miss all six curves by 0.14 <!-- claim: c13_half_low --> to 0.44 <!-- claim: c13_half_high --> A/cm². With the factor 0.52 <!-- claim: c13_d --> in both cases the largest ratio is 1.117 <!-- claim: c13_both --> and the exit ratio 1.059 <!-- claim: c13_both_exit -->. For a real cell the current therefore identifies the reforming model only when the diffusivities are known independently.
- **Fig. 4 is the authors' calibration, not a test.** They adjusted the two exchange constants and the leakage constants to measured cell performance, for which they cite Jiang and Virkar (2003; not read for this page). The two panels share one mixture, 50 % H₂: there the computed current is 1.39 <!-- claim: f4_low --> to 1.63 <!-- claim: f4_high --> times the measured one between 0.48 and 0.2 V (read from the figure). The other mixtures differ between the panels. The paper itself writes that "the fit is not perfect" (p. A2436).
- **Reforming stays far from equilibrium:** the largest Q/K in the channel is 0.0054 <!-- claim: c11_max --> beyond the first tenth of the channel.
- **The pressure rise is Knudsen friction:** 13.34 <!-- claim: c14_base --> kPa at the inlet, 0.21 <!-- claim: c14_h2 --> kPa when all species have the Knudsen coefficient of hydrogen at the same current.
- **Table I and thermodynamics.** Five of six internal loops close; the one through HCO gives -0.164 <!-- claim: c2_hco -->. With the sticking factor the implied equilibrium constants are 0.524 <!-- claim: k_smr --> (reforming), 1.653 <!-- claim: k_wgs --> (shift) and 0.969 <!-- claim: k_h2o --> (hydrogen oxidation) times those of NIST at 800 °C. With these constants in the equilibrium case the largest ratio is 1.118 <!-- claim: r4_own_peak --> and the exit ratio 1.030 <!-- claim: r4_own_exit --> (1.028 <!-- claim: c8_exit --> with those of NIST).
- **Misprints, and points to read with care:**
  - The anode is "1.22 cm thick" in the text (p. A2435) and 1220 µm in Table II; the table is used.
  - Table II gives the conductivity prefactor in S/cm; Eq. 27 needs S K/cm. The unit of the hydrogen desorption prefactor should be cm²/(mol s).
  - The reversible potential written with oxygen pressures has the opposite sign to Eq. 24; Eq. 24 is used.
  - The cathode exponents of Eq. 45 use F for a two-electron step; Eqs. 45-46 are used as printed.
  - The text puts the concentration overpotential between 0.1 and 0.2 V; the drawn difference in Fig. 6 falls to about 0.08 V near 1 cm (read by eye).
- **A limit of the method:** at 0.8 V and 25 cm the kinetic efficiency is 57.95 <!-- claim: r7_kin --> %, equilibrium gives 57.27 <!-- claim: r7_nist --> % with NIST constants and 58.04 <!-- claim: r7_own --> % with those of Table I. The sign depends on the constants, so the page draws no conclusion there.
- **A missed window:** the self-convergence order on 20, 40 and 80 cells is 2.353 <!-- claim: c15_order -->, outside the planned 1.9 to 2.1. It falls towards 2 on finer grids; with a two-point wall gradient it is 1.980 <!-- claim: c15_two_point -->. The extrapolated current agrees with collocation.
- **Not tested:** the mechanism in this cell (there are no measurements of it), coke and nickel oxide.

## Corrections

- 2026-12-23: said that the two panels of Fig. 4 are for different mixtures and cannot be subtracted. Both panels show 50 % H₂, and there the computed current is 1.39 <!-- claim: f4_low --> to 1.63 <!-- claim: f4_high --> times the measured one between 0.48 and 0.2 V.
- 2026-12-23: said that Fig. 4 excludes the refit with lower diffusivities. Only its computed curves do; the measured curves do not exclude the lower diffusivities, and their halfway points do not agree with them either.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (mechanism, dusty gas, cell law, the finite-volume anode, the collocation and initial-value routes, the channels and the studies), `test_model.py`, `data/`.
