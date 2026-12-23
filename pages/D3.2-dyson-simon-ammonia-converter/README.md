# D3.2: ammonia synthesis converter, is Eq 39 good enough to size the beds?

**For the two ammonia converters designed on this page, with the heat capacity and bed inlet temperature chosen here, the shortcut that Dyson and Simon (1968) print, the rate times a polynomial for the effectiveness factor (Eqs 40 and 39), gives the bed volume within 4% <!-- claim: r4p_within_tol --> of their own pellet model for 19 <!-- claim: r4p_within4_total --> of 21 <!-- claim: r4_beds_total --> beds; the last intercooled bed at 150 and 225 atm comes out 9% <!-- claim: r4p_under_I150_b4 --> and 13% <!-- claim: r4p_under_I225_b4 --> too small.**
Those two beds end close to equilibrium, where the polynomial is above 1 over the whole bed: there, solve the pellet. The pellet model is Eq 37 as printed, with the compressibility that the paper leaves without a value taken in two ways.
The converters are designs of this page, and nothing is compared with plant data.

- **Structures:** `S2` (adiabatic plug-flow bed), `S8` (a pellet solve nested in every quadrature node)
- **Reference:** D. C. Dyson and J. M. Simon, Ind. Eng. Chem. Fundam. 7(4), 605-610 (1968), doi 10.1021/i160028a013, read in full from the page images. Temkin and Pyzhev
  (named in the abstract, not in the reference list; 1940 is the catalogue's citation), Temkin (1950) and Nielsen's converter work were not consulted.
- **Data:** Figure 2's contour maxima and trajectory (digitised, reading errors in the sidecars), independent check values; Table I and the rate law are loaded from page C2.3
- **Status:** published
- **Runtime:** 200 to 450 s on the four-core machines of the repository checks, about 900 s on one core; the beds run in parallel on Linux when several cores are available

## Finding

- **Eq 37 as printed** (the reference of the opening; the compressibility of Eq 34 taken as 1 or from Eqs 6 to 8), at the base heat capacity 7.0 <!-- claim: r4_cp_base --> cal/(mol K): Eq 39 is AGREE (|dist| within 1% <!-- claim: r4_agree_tol -->
  of the band) for 9 <!-- claim: r4p_agree_total --> of 21 <!-- claim: r4_beds_total --> distinct beds, MARGINAL for 10 <!-- claim: r4p_marginal_total --> and FAIL (5% <!-- claim: r4_fail_tol --> or more) for 2 <!-- claim: r4p_fail_total -->: the last intercooled bed at 150 and 225 atm, where Eq 39 exceeds 1 over the whole bed
  (smallest values 1.0282 <!-- claim: r4_xi39_min_I150_b4 --> and 1.0428 <!-- claim: r4_xi39_min_I225_b4 -->) and undersizes the bed (dist -9.2% <!-- claim: r4p_dist_I150_b4 --> and -12.8% <!-- claim: r4p_dist_I225_b4 -->).
- **All four readings** (adding Eq 37 with the inerts left out of its numerator, a reconstruction that the paper does not print): the band is wider, and Eq 39 is AGREE for 17 <!-- claim: r4_agree_total --> of 21 beds (every quench bed, 12 <!-- claim: r4_agree_quench --> of 12 <!-- claim: r4_quench_beds_total -->),
  MARGINAL for 2 <!-- claim: r4_marginal_total --> and FAIL for 2 <!-- claim: r4_fail_total -->, the same two beds (dist -9.2% <!-- claim: r4_dist_I150_b4 --> and -12.8% <!-- claim: r4_dist_I225_b4 -->, below even the fine-catalyst volume).
- **Thresholds and T\*.** Beds ending below the temperature at which Eq 39 crosses 1 on the equilibrium line (page C2.3): 4 <!-- claim: r4_below_Tstar_beds -->, AGREE for 0 <!-- claim: r4_below_Tstar_agree -->;
  beds ending above it: 17 <!-- claim: r4_above_Tstar_beds -->, AGREE for 17 <!-- claim: r4_above_Tstar_agree --> (four readings). This is a count in the chosen family, not a rule. The thresholds were fixed in the plan, with the planner's check values known.
  With 2% <!-- claim: r4_loose_agree_tol --> and 10% <!-- claim: r4_loose_fail_tol --> in place of 1% <!-- claim: r4_agree_tol --> and 5% <!-- claim: r4_fail_tol --> on the bed volume, 1 <!-- claim: r4_loose_fail_total --> bed fails (I225 b4). Page C2.3's rule is another one: it is set on the effectiveness factor at a point and counts Eq 39 above 1 as a failure, which holds at every point of both failing beds. No verdict is undecided (0 <!-- claim: r4_undecided_beds -->).
- **Heat capacity** (the chosen value 7.0 <!-- claim: r4_cp_base --> cal/(mol K) is not printed): with Eq 37 as printed, at 6.3 <!-- claim: r4_cp_low --> the beds split 7 <!-- claim: r4p_cp6p3_agree -->, 12 <!-- claim: r4p_cp6p3_marginal --> and 2 <!-- claim: r4p_cp6p3_fail -->
  (AGREE, MARGINAL, FAIL) and at 7.7 <!-- claim: r4_cp_high --> they split 7 <!-- claim: r4p_cp7p7_agree -->, 11 <!-- claim: r4p_cp7p7_marginal --> and 3 <!-- claim: r4p_cp7p7_fail -->. With all four readings the splits are 16 <!-- claim: r4_cp6p3_agree -->, 3 <!-- claim: r4_cp6p3_marginal --> and 2 <!-- claim: r4_cp6p3_fail --> at 6.3 <!-- claim: r4_cp_low -->
  and 17 <!-- claim: r4_cp7p7_agree -->, 1 <!-- claim: r4_cp7p7_marginal --> and 3 <!-- claim: r4_cp7p7_fail --> at 7.7 <!-- claim: r4_cp_high -->; the third FAIL there (1 <!-- claim: r4_cp7p7_nonlast_fail --> bed beyond the last intercooled beds) is I225 b3, which is MARGINAL at the base value.
- **The maximum-rate locus** (obtained by solving the condition derived from Eqs 1, 2, 6 to 8 and 18) passes within the reading error of 5 <!-- claim: r2_nose_within_reading_error --> of the 5 digitised maxima of Figure 2's contours.
- **The heat of reaction** is not printed; derived from Eq 2 and Eqs 6 to 8 it is -26123 <!-- claim: r1_dH_real_TC --> cal/mol N2 at the test condition of the notebook (150 atm, 723.15 K, for the reference mixture at conversion 0.20), where the maximum-rate temperature
  is 749.4 <!-- claim: r2_Tm_TC --> K.

## Limits and case-file corrections

The paper prints no bed volumes, feed rate, heat of reaction or heat capacity, and the conditions of its Figure 2 trajectory (its four beds can only be read from the drawing) and of Figure 4 (Nielsen's converter) are not printed, so the page does not
reproduce the paper's converter computations. The case file's "50 atm" plane is 150 atm (Figure 2) and 300 atm (Figure 3), and Figure 2 does draw a four-bed cold-shot trajectory without
conditions. The failures depend on the chosen bed inlet temperature, for the 8 <!-- claim: r4_tin_beds_total --> beds of the intercooled converters at 150 and 225 atm: with beds 2 to 4 entering at 703.15 K no bed fails<!-- claim: r4p_tin703_fail_total --> with Eq 37 as printed or with all four readings<!-- claim: r4_tin703_fail_total -->;
at 733.71 K, the coldest reheat of the Figure 2 trajectory as read, 2 <!-- claim: r4p_tin734_nonagree_total --> of them are not AGREE with Eq 37 as printed and none<!-- claim: r4_tin734_nonagree_total --> with all four readings. The page names no cause for the failures of Eq 39 and claims nothing about Temkin and Pyzhev or Nielsen. The Nielsen (1956) correction factors for particle size, reduction, poisoning and aging, which the paper says Eq 40 needs (p. 610), are left out. The ammonia-free inlet is not computed.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (adiabatic beds, quench and intercooler, converter, heat of reaction, maximum-rate locus; no import of page C2.3),
`closed_form.py` (second routes), `test_model.py`, `data/` (Figure 2 readings and check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written by the notebook.

## Corrections

- 2026-12-23: the page said "against the band of the paper's own pellet model" and counted its beds against a band of four readings. Two of the four leave the inerts out of the numerator of Eq 37, which the paper prints as 1 - X_ig (p. 609). Against the band of the two readings with Eq 37 as printed, Eq 39 is AGREE for 9 <!-- claim: r4p_agree_total -->, MARGINAL for 10 <!-- claim: r4p_marginal_total --> and FAIL for 2 <!-- claim: r4p_fail_total --> of 21 <!-- claim: r4_beds_total --> beds; the counts 17 <!-- claim: r4_agree_total -->, 2 <!-- claim: r4_marginal_total --> and 2 <!-- claim: r4_fail_total --> hold for all four readings.
- 2026-12-23: the page said "every bed agrees" at the coldest reheat of the Figure 2 trajectory. That was computed for the 8 <!-- claim: r4_tin_beds_total --> beds of the intercooled converters at 150 and 225 atm and for the band of all four readings; with Eq 37 as printed 2 <!-- claim: r4p_tin734_nonagree_total --> of them are not AGREE.
- 2026-12-23: the Reuse section said "a converter that knows nothing of ammonia" and listed `converter` among its functions. `converter` takes its temperature rise from the ammonia heat of Eqs 2 and 6 to 8 and cannot be used for another reaction; the other functions can.
- 2026-12-23: the Background said "The text says only that" a trajectory for a plausible set of industrial conditions is displayed. The paper's sentence goes on to say that the trajectory shows the approximate region of the eta, T plane of industrial importance (p. 607). The bed that fails at 150 atm starts at a higher conversion than any point of the trajectory as read.
- 2026-12-23: the page said "Under page C2.3's thresholds the number of failing beds is" 1. With 2% <!-- claim: r4_loose_agree_tol --> and 10% <!-- claim: r4_loose_fail_tol --> on the bed volume 1 <!-- claim: r4_loose_fail_total --> bed fails; page C2.3's rule is set on the effectiveness factor at a point and counts Eq 39 above 1 as a failure, which holds at every point of both failing beds.
- 2026-12-23: the page said the paper does not print "any converter design (beds, volumes, quench fractions, inlet temperatures, feed rate)" and that "the paper leaves its feed unspecified". Figure 2 draws four beds with their temperatures and conversions, and p. 607 says that the inlet mixture of both figures is inert-free and stoichiometric. Not printed: bed volumes, a feed rate, the heat of reaction, a heat capacity and the conditions of the trajectory.
- 2026-12-23: the page called the bed inlet "the low end of the mapped domain of C2.3 (650 to 800 K)". The bed inlet lies inside that domain, above its low end.
- 2026-12-23: the page said the run takes "about 220 s with the beds in parallel" and "about 650 s serial". One core takes about 900 s.
