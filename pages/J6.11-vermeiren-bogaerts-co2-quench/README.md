# J6.11: Vermeiren and Bogaerts (2020): why heated CO2 passes its equilibrium there, and how fast it must cool

A published kinetic model of CO2 splitting in warm plasmas also runs a reference case: CO2 that is only heated and then cooled at once. Its conversion lies above chemical equilibrium. The page tests the printed rate constants against the equilibrium constants, finds the pair that makes most of the difference, repeats the calculation with sets whose pairs fit, and shows how fast the gas must then be cooled. A short pymrm model follows a hot core that mixes with cold gas.

- **Structures:** `S1` (a closed parcel in time), `S6` (rings of a tube marched along its length)
- **Reference:** V. Vermeiren and A. Bogaerts, J. Phys. Chem. C 124(34), 18401-18415 (2020), doi `10.1021/acs.jpcc.0c04257`, read from the authors' manuscript (its page numbers are used) and the supporting information
- **Rate sets:** D. C. M. van den Bekerom et al., Plasma Sources Sci. Technol. 28, 055015 (2019), doi `10.1088/1361-6595/aaf519`, Table 1; GRI-Mech 3.0 (mechanism file); V. Kotov, C. Kiefer and A. Hecimovic, arXiv 2312.08808 (2023), Table 2; E. Ranzi, P. E. A. Debiagi and A. Frassoldati, ACS Sustainable Chem. Eng. 5, 2882 (2017), supporting information
- **Also read:** A. J. Wolf et al., J. Phys. Chem. C 124, 16806-16819 (2020), manuscript, whose ring model is the origin of the one used here; A. W. van de Steeg et al., ACS Energy Lett. 6, 2876-2881 (2021), doi `10.1021/acsenergylett.1c01206`, who compared three other rate sets with equilibrium
- **Data:** rate constants and thermodynamic coefficients (tier 2); values of Figs. 1, 3, 11 to 15, S2 and S4 DIGITISED from the vector drawings (tier 4, model results of the paper); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Vermeiren and Bogaerts (2020) calculate that CO2 heated with 4 eV per molecule at 100 mbar, without any plasma effect, keeps 81 % <!-- claim: c7_paper --> conversion when it is cooled at once; chemical equilibrium at that energy has 69 % <!-- claim: c7_equilibrium -->. Most of the difference comes from one pair of their rate constants: at 3000 K the printed constants of CO2 + O → CO + O2 and of its reverse have a ratio 26 <!-- claim: c1_rho2_3000 --> times the equilibrium constant. With that pair made to fit, or with published sets whose pairs fit, the same calculation gives 59 % <!-- claim: c7_low --> to 68 % <!-- claim: c7_high -->. The advice of the paper, to cool fast at the maximum, stands, and faster cooling is needed: to keep nine tenths of the CO, the cooling constant c of the paper must be at least 3 <!-- claim: c8_c_min -->, and with some sets 40 <!-- claim: c8_c_GRI --> to 134 <!-- claim: c8_c_max -->, where the printed constants ask for 0.03 <!-- claim: c8_c_S4 -->. The authors ask for caution with their absolute values and rely on the trends.**

Conversion is the share of the CO2 that is split. `c` multiplies the heat loss by plain conduction in a tube of `7 mm` radius.

- **Which pair.** In all 18 combinations of kept and rebuilt pairs of the printed table the excess over equilibrium stays when the pair CO2 + O is as printed and goes when it is made to fit. Which of its two constants is off is not established. The authors state that the uncertainty of their neutral reactions can be larger above `2000 K` (p. 7).
- **Sets whose pairs fit** do not pass equilibrium by more than a tenth of a point at 2 to 5 eV per molecule and `100 mbar`, or at `1 bar`. GRI-Mech, Kotov et al. and Ranzi et al. have nearly the same constant for CO + O2, so they are not independent witnesses.
- **The paper's bars.** With the printed table this page's parcel meets the four bars of heated and quenched gas within 3.7 <!-- claim: c4_rms --> points (rms). The heat capacity and the heating power are not printed. A lower heat capacity of CO2, inferred from the paper's temperature at 2 eV, and the rate of CO + O + M that its Fig. S2 draws bring this to 1.03 <!-- claim: c4_rms_less_heat --> points; the verdict on the pair stays.
- **A rule that was missed.** The page had set `2 %` for the highest temperature at 3, 4 and 5 eV; 2 <!-- claim: c4_T_max --> of the three meet it.
- **Cooling.** The needed `c` differs between the sets far more than the conversion does. The recombination of O atoms is one reason: ten times faster in GRI-Mech it lowers `c` to 4.18 <!-- claim: c8_OOM10 -->. For a straight line to `300 K` the sets need rates of the order of the `1e6 K/s` that Wolf et al. cite.
- **A hot core in cold gas.** With a fifth of the gas hot (core of `3 mm`, `100 mbar`) the constants of van den Bekerom et al. leave 13.8 % <!-- claim: c12_fifth_B1 --> of the CO after `10 s` in the warm mixture: mixing protects the CO only when the mixture is cold.
- **Misprints and conflicts in the paper.** The prefactor of N9 (O2 + M) is suspected to be `3.0e-12` in place of `3.0e-16`; no verdict depends on it. Page 16 prints "∼ 20-25 %" after slow cooling, pages 32, 37 and 38 print "27-28 %".
- **Limits.** Four species, one temperature, no plasma. The page does not say where a real gas or an experiment ends, and no set of constants is called the right one.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (thermodynamics, rate sets, the parcel, the pymrm ring model `Core`, the reuse functions `pair_ratio` and `needed_cooling`), `test_model.py`, `data/` (constants, coefficients, digitised values and check values, each with a provenance sidecar).
