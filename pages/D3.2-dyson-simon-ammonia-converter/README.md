# D3.2: ammonia synthesis converter, is Eq 39 good enough to size the beds?

Dyson and Simon (1968) print a rate law, a pellet model and a polynomial effectiveness factor (Eq 39, Table I) for ammonia synthesis and use the rate with Eq 39 as Eq 40 (p. 610), but print no converter design. This page builds two four-bed converters of its own choosing (cold-shot and intercooled) at 150, 225 and 300 atm and compares the bed volume
with Eq 39 against the band of the paper's own pellet model, solved with pymrm at every quadrature node of every bed.

- **Structures:** `S2` (adiabatic plug-flow bed), `S8` (a pellet solve nested in every quadrature node)
- **Reference:** D. C. Dyson and J. M. Simon, Ind. Eng. Chem. Fundam. 7(4), 605-610 (1968), doi 10.1021/i160028a013, read in full from the page images. Temkin and Pyzhev
  (named in the abstract, not in the reference list; 1940 is the catalogue's citation), Temkin (1950) and Nielsen's converter work were not consulted.
- **Data:** Figure 2's contour maxima and trajectory (digitised, reading errors in the sidecars), independent check values; Table I and the rate law are loaded from page C2.3
- **Status:** published
- **Runtime:** about 220 s with the beds in parallel on a 16-core Linux workstation (`meta.yaml` `runtime_seconds`); about 650 s serial (one core, or any platform other than Linux)

## Finding

**In the two chosen converters at the base heat capacity, Eq 39 agrees (|dist| within 1% <!-- claim: r4_agree_tol --> of the pellet-model band) at 150, 225 and 300 atm for
17 <!-- claim: r4_agree_total --> of 21 <!-- claim: r4_beds_total --> distinct beds (every quench bed, 12 <!-- claim: r4_agree_quench --> of 12 <!-- claim: r4_quench_beds_total -->), is MARGINAL for 2 <!-- claim: r4_marginal_total -->
and fails (|dist| at or beyond 5% <!-- claim: r4_fail_tol -->) for 2 <!-- claim: r4_fail_total -->: the last intercooled bed at 150 and 225 atm, where Eq 39 exceeds 1 over the whole bed (smallest values 1.0282 <!-- claim: r4_xi39_min_I150_b4 -->
and 1.0428 <!-- claim: r4_xi39_min_I225_b4 -->) and undersizes the bed (dist -9.2% <!-- claim: r4_dist_I150_b4 --> and -12.8% <!-- claim: r4_dist_I225_b4 -->), below even the fine-catalyst volume.**
Beds ending below the temperature at which Eq 39 crosses 1 on the equilibrium line (page C2.3): 4 <!-- claim: r4_below_Tstar_beds -->, AGREE for 0 <!-- claim: r4_below_Tstar_agree -->;
beds ending above it: 17 <!-- claim: r4_above_Tstar_beds -->, AGREE for 17 <!-- claim: r4_above_Tstar_agree -->. This is a count in the chosen family, not a rule. The thresholds were fixed in the plan, with the planner's check values known. Under page C2.3's thresholds the number of failing beds is 1 <!-- claim: r4_c23rule_fail_total -->. No verdict is undecided (0 <!-- claim: r4_undecided_beds -->).

- **Heat capacity** (the chosen value): at the lower variant, 6.3 <!-- claim: r4_cp_low --> cal/(mol K), the beds split 16 <!-- claim: r4_cp6p3_agree -->, 3 <!-- claim: r4_cp6p3_marginal --> and 2 <!-- claim: r4_cp6p3_fail -->
  (AGREE, MARGINAL, FAIL); at the upper variant, 7.7 <!-- claim: r4_cp_high --> cal/(mol K), they split 17 <!-- claim: r4_cp7p7_agree -->, 1 <!-- claim: r4_cp7p7_marginal --> and 3 <!-- claim: r4_cp7p7_fail -->;
  the third FAIL there (1 <!-- claim: r4_cp7p7_nonlast_fail --> bed beyond the last intercooled beds) is I225 b3, which is MARGINAL at the base value 7.0 <!-- claim: r4_cp_base --> cal/(mol K).
- **The maximum-rate locus** (obtained by solving the condition derived from Eqs 1, 2, 6 to 8 and 18) passes within the reading error of 5 <!-- claim: r2_nose_within_reading_error --> of the 5 digitised maxima of Figure 2's contours.
- **The heat of reaction** is not printed; derived from Eq 2 and Eqs 6 to 8 it is -26123 <!-- claim: r1_dH_real_TC --> cal/mol N2 at the test condition of the notebook (150 atm, 723.15 K, for the reference mixture at conversion 0.20), where the maximum-rate temperature
  is 749.4 <!-- claim: r2_Tm_TC --> K.

## Limits and case-file corrections

The paper prints no converter design, heat of reaction or heat capacity, and the conditions of its Figure 2 trajectory and of Figure 4 (Nielsen's converter) are not printed, so the page does not
reproduce the paper's converter computations. The case file's "50 atm" plane is 150 atm (Figure 2) and 300 atm (Figure 3), and Figure 2 does draw a four-bed cold-shot trajectory without
conditions. The failures depend on the chosen bed inlet temperature: with beds 2 to 4 of the intercooled converter entering at 703.15 K no bed fails<!-- claim: r4_tin703_fail_total -->, and at 733.71 K, the coldest reheat of the Figure 2 trajectory as read, every bed agrees<!-- claim: r4_tin734_nonagree_total -->. The page names no cause for the failures of Eq 39 and claims nothing about Temkin and Pyzhev or Nielsen. The ammonia-free inlet is not computed.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (adiabatic beds, quench and intercooler, converter, heat of reaction, maximum-rate locus; no import of page C2.3),
`closed_form.py` (second routes), `test_model.py`, `data/` (Figure 2 readings and check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
