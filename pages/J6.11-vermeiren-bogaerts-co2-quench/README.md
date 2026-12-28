# J6.11: Vermeiren and Bogaerts (2020): why heated CO2 passes its equilibrium there, and what that means for cooling

A published kinetic model of CO2 splitting in warm plasmas also runs a reference case: CO2 that is only heated and then cooled at once. Its conversion lies above chemical equilibrium. The page tests the printed rate constants against the equilibrium constants, finds the pair that makes most of the difference, repeats the calculation with sets whose pairs fit, and shows that these sets ask for faster cooling than the printed constants do. A short pymrm model follows a hot core that mixes with cold gas.

- **Structures:** `S1` (a closed parcel in time), `S6` (rings of a tube marched along its length)
- **Reference:** V. Vermeiren and A. Bogaerts, J. Phys. Chem. C 124(34), 18401-18415 (2020), doi `10.1021/acs.jpcc.0c04257`, read from the authors' manuscript (its page numbers are used) and the supporting information
- **Rate sets:** D. C. M. van den Bekerom et al., Plasma Sources Sci. Technol. 28, 055015 (2019), doi `10.1088/1361-6595/aaf519`, Table 1; GRI-Mech 3.0 (mechanism file); V. Kotov, C. Kiefer and A. Hecimovic, arXiv 2312.08808 (2023), Table 2; E. Ranzi, P. E. A. Debiagi and A. Frassoldati, ACS Sustainable Chem. Eng. 5, 2882 (2017), supporting information
- **Also read:** A. J. Wolf et al., J. Phys. Chem. C 124, 16806-16819 (2020), manuscript, whose ring model is the origin of the one used here; A. W. van de Steeg et al., ACS Energy Lett. 6, 2876-2881 (2021), doi `10.1021/acsenergylett.1c01206`, who compared three rate sets, one of them used by the group of Bogaerts, with measurements and note that all three reasonably approach equilibrium; P. Koelman et al., Plasma Process. Polym. 14, 1600155 (2017), doi `10.1002/ppap.201600155`, Table A3 (pair 2)
- **Data:** rate constants and thermodynamic coefficients (tier 2); values of Figs. 1, 3, 11 to 15, S2 and S4 DIGITISED from the vector drawings (tier 4, model results of the paper); independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Hot CO2 splits into CO and oxygen, and the CO burns back to CO2 unless the gas is cooled fast. For CO2 that is only heated, with 4 eV per molecule at `100 mbar` and no plasma effect, and cooled at once at its highest conversion, Vermeiren and Bogaerts (2020) calculate that 81 % <!-- claim: c7_paper --> stays split, where chemical equilibrium at that energy has 69 % <!-- claim: c7_equilibrium -->. **Most of the difference comes from one pair of their rate constants: those printed for CO2 + O → CO + O2 and for its reverse have a ratio more than twenty <!-- claim: c1_rho2_min --> times the equilibrium constant, and this page's copy of the calculation falls from 77 % <!-- claim: c7_S4 --> with the printed constants to between 59 % <!-- claim: c7_low --> and 68 % <!-- claim: c7_high --> with that pair made to fit or with published sets whose pairs fit.** Their advice, to cool fast from the highest conversion, stands; the five sets tried here whose pairs fit all ask for faster cooling than the printed constants do <!-- claim: c8_ratio_all -->: to keep nine tenths of the CO, 0.6 <!-- claim: c9_min --> to 1.5 <!-- claim: c9_max --> million K/s on a straight line in time to 300 K, against 0.04 <!-- claim: c9_S4 -->. The authors ask for caution with their absolute values and rely on the trends, so the conversion is no design value, and the cooling rate only a guide at these conditions.

A pair *fits* when its two constants have the equilibrium constant as ratio. Whether one constant of the printed pair is off or both are is not established.

- **The copy is not exact.** Heat capacities and heating power are not printed. It meets the four quenched conversions within 3.7 <!-- claim: c4_rms --> points (rms); after slow cooling it leaves 19.6 % <!-- claim: c4_slow_S4 -->, the paper 27.4 % <!-- claim: c4_slow_paper --> (DIGITISED).
- **The cooling constant `c` differs more than the rate.** It multiplies the conduction loss in a `7 mm` tube and must be 3.1 <!-- claim: c8_c_min --> to 134 <!-- claim: c8_c_max --> with the five sets, against 0.03 <!-- claim: c8_c_S4 --> as printed. At `1 bar` the rate must be 48 <!-- claim: c10_min --> to 92 <!-- claim: c10_max --> times higher.
- **Whether a warm mixture keeps its CO depends on the rate set.** In a pymrm ring model without heating, turbulence or wall losses, a fifth of the gas starts hot (`3 mm` core, `100 mbar`, chosen). After `10 s` 13.8 % <!-- claim: c12_fifth_B1 --> of the CO is left with the set of van den Bekerom et al., 65 % <!-- claim: c12_fifth_min --> to 83 % <!-- claim: c12_fifth_max --> with the others.

No plasma; no set is called right.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (thermodynamics, rate sets, the parcel, the pymrm ring model `Core`, the reuse functions `pair_ratio` and `needed_cooling`), `test_model.py`, `data/` (constants, coefficients, digitised values and check values, each with a provenance sidecar).
